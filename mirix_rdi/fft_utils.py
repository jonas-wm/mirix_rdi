

from numpy.fft import fft2, ifft2
from scipy.ndimage import fourier_shift, rotate, shift
import numpy as np
from scipy.optimize import minimize
from oakley import Message, cstr
from typing import Literal
from scipy.ndimage import generic_filter, distance_transform_edt, gaussian_filter
import copy



# --------------------- #
# !-- Preprocessing --! #
# --------------------- #


def remove_bad_pixel(image_array2d:np.ndarray, threshold:float = 4, generic_filter_kernel_size:int = 5) -> np.ndarray:
    """
    Identifies bad pixels and replaces by nan values. Use `fill_nans_image` next to apply RDI or PCA.
    
    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image.
    threshold : float, optional
        Threshold in number of standard deviations to identify bad pixels, by default 4.
    generic_filter_kernel_size : int, optional
        Size of the filter kernel, by default 5. This represents the size of the neighborhood used to compute the mean and std (std over all pixels inside square of size x size).
    
    Returns
    -------
    np.ndarray
        Image with bad pixels replaced by NaN values.
    """
    assert threshold > 0, "Threshold must be positive!"
    assert isinstance(generic_filter_kernel_size, int) and generic_filter_kernel_size % 2 == 1, "generic_filter_kernel_size must be an odd integer!"
    
    # 1. Prepare std and mean on neighbours
    mask = np.ones((generic_filter_kernel_size, generic_filter_kernel_size))
    center = generic_filter_kernel_size // 2
    mask[center, center] = 0  # Exclude the center pixel from the calculation
    
    # 2. Compute std and mean images
    mean_image = generic_filter(
        image_array2d,
        function=lambda x: np.nanmean(x[mask.flatten().astype(bool)]),
        size=generic_filter_kernel_size,
        mode='constant',
        cval=np.nan
    )
    
    std_image = generic_filter(
        image_array2d,
        function=lambda x: np.nanstd(x[mask.flatten().astype(bool)]),
        size=generic_filter_kernel_size,
        mode='constant',
        cval=np.nan
    )
    
    # 3. Identify bad pixels
    deviation_image = (image_array2d - mean_image) / std_image  
    anomaly_mask = np.abs(deviation_image) > threshold
    image_array2d = copy.deepcopy(image_array2d)
    image_array2d[anomaly_mask] = np.nan
    return image_array2d


def fill_nans_image(image_array2d:np.ndarray, method:Literal["nn", "nnmean"] = "nnmean", window_size:int = 5) -> np.ndarray:
    """
    Removes NaN values from a 2D image by applying a generic filter that replaces NaNs with the mean of surrounding pixels.
    
    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image with potential NaN values.
    method : Literal, optional
        Method to fill NaNs, either by taking the value of the nearest neighbor ("nn") or the mean of surrounding pixels ("nnmean"), by default "nnmean".
    generic_filter_kernel_size : int, optional
        Size of the filter kernel, by default 7. This represents the size of the neighborhood used to compute the mean (mean over all pixels inside square of size x size).
    """
    match method:
        case "nn":
            nan_msk = np.isnan(image_array2d)
            distance, indices = distance_transform_edt(nan_msk, return_indices=True)
            image_2d_filled = copy.deepcopy(image_array2d)
            image_2d_filled[nan_msk] = image_array2d[tuple(indices[:, nan_msk])]
            return image_2d_filled
        case "nnmean":
            # find all bad pixels (there shouldn't be too many)
            bad_pixels = np.isnan(image_array2d)
            # create window_size x window_size masks
            shifted_images = [
                np.roll(image_array2d, shift=(i,j))
                for i in np.arange(-window_size//2, window_size//2 + 1)
                for j in np.arange(-window_size//2, window_size//2 + 1)
            ]
            averaged_image = np.nanmean(shifted_images, axis=0)
            image_2d_filled = copy.deepcopy(image_array2d)
            image_2d_filled[bad_pixels] = averaged_image[bad_pixels]
            return image_2d_filled

# -------------- #
# !-- Shifts --! #
# -------------- #

def shift_image(image_array2d:np.ndarray, dx:float, dy:float, no_fft:bool = False) -> np.ndarray:
    """
    Shift an image by (dx, dy) using Fourier shift theorem, to avoid shape issues related to interpolation.
    
    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image to be shifted.
    dx : float
            Shift in x direction (pixels).
    dy : float
        Shift in y direction (pixels).
    no_fft : bool, optional
        If True, uses np.roll for integer shifts only (no subpixel accuracy), by default False.

    Returns
    -------
    np.ndarray
        Shifted image as a 2D array.
    """
    # 1. For the integer part of the shift, use np.roll
    int_dx = int(np.round(dx))
    int_dy = int(np.round(dy))
    shifted_image = np.roll(image_array2d, shift=(int_dy, int_dx), axis=(0, 1))
    if no_fft:
        return shifted_image
    
    # 2. For the fractional part of the shift, use Fourier shift theorem
    dx = dx - int_dx
    dy = dy - int_dy
    
    shifted_image = shift(shifted_image, shift=(dy, dx), order=3, mode='reflect')

    return shifted_image
    
    

def rotate_image(image_array2d: np.ndarray, angle_deg: float) -> np.ndarray:
    """
    Rotate a 2D image by a given angle using cubic interpolation of pixels.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image to be rotated.
    angle_deg : float
        Rotation angle in degrees. Positive values correspond to counter-clockwise rotation.

    Returns
    -------
    np.ndarray
        Rotated image as a 2D array.
    """
    rotated_image = rotate(image_array2d, angle=-angle_deg, reshape=False, order=3, mode='reflect')
    return rotated_image


def apply_rdi(image_array2d:np.ndarray, reference_array2d:np.ndarray, mask: np.ndarray = None, allow_intercept:bool = True) -> np.ndarray:
    """
    Apply Reference Differential Imaging (RDI) by subtracting the reference image from the science image. Finds the optimal scaling factor to minimize the residuals.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the science image.
    reference_array2d : np.ndarray
        2D array representing the reference image.
    mask : np.ndarray, optional
        A boolean mask to define the fitting region. If None, the full image is used.
    allow_intercept : bool, optional
        If True, allows for a constant offset (intercept) in the scaling. Should not matter if background subtraction is applied.

    Returns
    -------
    np.ndarray
        RDI-processed image as a 2D array.
    """
    if mask is None:
        mask = np.ones_like(image_array2d, dtype=bool)

    if allow_intercept:
        image_array2d = image_array2d - np.mean(image_array2d[mask])
        reference_array2d = reference_array2d - np.mean(reference_array2d[mask])

    scale_factor = np.sum(image_array2d[mask] * reference_array2d[mask]) / np.sum(reference_array2d[mask]**2)
    return image_array2d - scale_factor * reference_array2d


def get_optimal_shift(image_array2d:np.ndarray, reference_array2d:np.ndarray, max_shift:float = None, auto_initialize:bool = True) -> tuple[float, float]:
    """
    For a given reference image and science image, find the optimal shift (dx, dy) to best center the reference image
    onto the science image, using lse minimization (after removing background).
    
    Parameters
    ----------
    reference_image : np.ndarray
        2D array of the reference image.
    science_image : np.ndarray
        2D array of the science image.
    max_shift : float, optional
        Maximum allowed shift in pixels. If the initial guess is above this threshold, it will be
        reset to (0, 0) to avoid local minima. Default is None, which means no threshold will be applied.
    auto_initialize : bool, optional
        If True, the optimization will be initialized with the shift corresponding to the maximal pixel of the
        image and reference. Defaults to True.
        
    Returns
    -------
    dx : float
        Optimal shift in x direction (pixels).
    dy : float
        Optimal shift in y direction (pixels).
    """
    from .bkgsub_utils import remove_background
    # replace images by background subtracted images
    image_array2d = remove_background(image_array2d)
    reference_array2d = remove_background(reference_array2d)
    
    # initilal guess: maximal pixel
    if auto_initialize:
        y_image, x_image = np.unravel_index(np.argmax(image_array2d), image_array2d.shape)
        y_ref, x_ref = np.unravel_index(np.argmax(reference_array2d), reference_array2d.shape)
        initial_dx = x_image - x_ref
        initial_dy = y_image - y_ref
        initial_guess = initial_dx, initial_dy # dx, dy, intercept
    else:
        initial_guess = (0, 0)

    if max_shift is not None:
        if np.abs(initial_dx) > max_shift or np.abs(initial_dy) > max_shift:
            initial_guess = (0, 0)
    
    
    def loss_function(dx, dy):
        shifted_reference = shift_image(reference_array2d, dx, dy)
        residuals = 0.5 * (apply_rdi(image_array2d, shifted_reference) + apply_rdi(shifted_reference, image_array2d)) # keep it symetrical!
        return np.sum(residuals**2)
    
    result = minimize(
        lambda params: loss_function(params[0], params[1]),
        initial_guess, method='Powell', bounds=((-max_shift, max_shift), (-max_shift, max_shift)) if max_shift is not None else None
    )
    dx, dy = result.x
    lse_min = result.fun

    #with Message(f"Optimal shift found: dx = {cstr(dx, format_spec = '.2f').green()} px, dy = {cstr(dy, format_spec = '.2f').green()} px", "#"):
    #    Message.print(f"LSE: {lse_min:.2e}")
    return dx, dy
    
    

def find_star_position(image_array2d:np.ndarray, centered:bool=False, pixel2arcsec:float = 1) -> tuple[float, float]:
    """
    Find the position of the star by fitting a gaussian to the image.
    
    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image.  
    centered : bool, optional
        Whether to return the shift w.r.t. the center of the image, or the absolute position in pixels, by default False.
    pixel2arcsec : float, optional
        Pixel scale in arcseconds per pixel, by default 1 (returns position in pixels).
        
    Returns
    -------
    x_star : float
        X position of the star (pixels by default)
    y_star : float
        Y position of the star (pixels by default)
    """
    # 1. Create centered gaussian profile
    y, x = np.indices(image_array2d.shape)
    y0, x0 = (np.array(image_array2d.shape) - 1) / 2
    r = np.sqrt((x - x0)**2 + (y - y0)**2)
    sigma = 2.0 # pixels # why not -> we basically find the brightest spot, averaged over a small area of 2 pixels
    gaussian2d = np.exp(-0.5 * (r**2) / (sigma**2))
    dx, dy = get_optimal_shift(image_array2d, gaussian2d) # by how much to shift the gaussia to match the image -> we need to apply the opposite to the image to center on gaussian (itself centered)
    
    if centered:
        position_x, position_y = dx, dy
    else:
        position_x, position_y = x0 + dx, y0 + dy
    position_x *= pixel2arcsec
    position_y *= pixel2arcsec
    return position_x, position_y


def center_image(image_array2d:np.ndarray, no_fft:bool = False) -> np.ndarray:
    """
    Center a PSF image by finding the best position for a gaussian fit. Then applies `shift_image` with optimal parameters.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image to be centered.
    no_fft : bool, optional
        If True, uses np.roll for integer shifts only (no subpixel accuracy), by default False.

    Returns
    -------
    np.ndarray
        Centered image as a 2D array.
    """
    dx, dy = find_star_position(image_array2d, centered=True)
    centered_image = shift_image(image_array2d, -dx, -dy, no_fft)
    return centered_image



def align_image(reference_array2d:np.ndarray, image_array2d:np.ndarray, kernel:float = 0) -> np.ndarray:
    """
    Align the reference image onto the science image by finding the optimal shift and applying it.
    
    Parameters
    ----------
    reference_array2d : np.ndarray
        2D array of the reference image.
    image_array2d : np.ndarray
        2D array of the science image.
    kernel : float, optional
        Gaussian kernel sigma to convolve the reference image before alignment, by default 0 (no convolution). In units of pixels. Recommended 1 lambda/D.
    
    Returns
    -------
    np.ndarray
        Aligned reference image as a 2D array.
    """
    reference_array2d_in = reference_array2d
    if kernel > 0:
        reference_array2d = convolve_image(reference_array2d, sigma=kernel)
        image_array2d = convolve_image(image_array2d, sigma=kernel) # convolution before or after should be equivalent
        
    dx, dy = get_optimal_shift(image_array2d, reference_array2d)
    aligned_reference = shift_image(reference_array2d_in, dx, dy) # we align the unconvolved reference of course
    return aligned_reference


# ------------ #
# !-- Crop --! #
# ------------ #

def crop_to(image_array2d: np.ndarray, shape:tuple[int]) -> np.ndarray:
    """
    Crop a 2D image to a given shape, centered on the image center.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image to be cropped.
    shape : tuple[int]
        Desired shape of the output image (ny, nx). Must be smaller than the input image shape, and respect
        the same parity (even or odd) as the input image shape, for each dimension.
    
    Returns
    -------
    np.ndarray
        Cropped image as a 2D array.
    """
    if isinstance(shape, int):
        shape = (shape, shape)

    ny, nx = image_array2d.shape
    sy, sx = shape

    assert sy <= ny and sx <= nx
    assert sy % 2 == ny % 2 and sx % 2 == nx % 2

    cy, cx = ny // 2, nx // 2
    hy, hx = sy // 2, sx // 2

    return image_array2d[
        cy - hy : cy + hy + (sy % 2),
        cx - hx : cx + hx + (sx % 2)
    ]



def crop_image(image_array2d:np.ndarray, fov_arcsec:float, pixel2arcsec:float = 0.11, center:tuple = None) -> np.ndarray:
    """
    Crop a 2D image to a given field of view (FOV) in arcseconds, centered on the provided center or the image center.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image to be cropped.
    fov_arcsec : float
        Desired field of view in arcseconds.
    pixel2arcsec : float, optional
        Pixel scale in arcseconds per pixel, by default 0.11. If set to 1, then fov is in pixels.
    center : tuple, optional
        (x, y) coordinates of the center in pixels (not in arcseconds, even if pixel2arcsec is set, and these coordinates are not relative to the center of the image). If None, uses the center of the image, by default None.

    Returns
    -------
    np.ndarray
        Cropped image as a 2D array.
    """
    fov_pxl = fov_arcsec / pixel2arcsec
    
    if center is None:
        y0, x0 = (np.array(image_array2d.shape) - 1) / 2 # if integer: at the center of the pixel. if half-integer: between pixels.
    else:
        x0, y0 = center
    
    # deduce the fov in pixels
    x_pixel_max = np.ceil(x0 + fov_pxl / 2).astype(int)
    x_pixel_min = np.floor(x0 - fov_pxl / 2).astype(int)
    y_pixel_max = np.ceil(y0 + fov_pxl / 2).astype(int)
    y_pixel_min = np.floor(y0 - fov_pxl / 2).astype(int)

    # make sure that we are not out of bounds
    x_pixel_min = max(0, x_pixel_min)
    y_pixel_min = max(0, y_pixel_min)
    x_pixel_max = min(image_array2d.shape[1], x_pixel_max)  
    y_pixel_max = min(image_array2d.shape[0], y_pixel_max)
    
    return image_array2d[y_pixel_min:y_pixel_max, x_pixel_min:x_pixel_max]



# --------------- #
# !-- Kernels --! #
# --------------- #

def convolve_image(image_array2d:np.ndarray, sigma:float, pixel2arcsec:float = 1) -> np.ndarray:
    """
    Convolve a 2D image with a given gaussian kernel.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image to be convolved.
    sigma : float
        Standard deviation for the Gaussian kernel.
    pixel2arcsec : float, optional
        Pixel scale in arcseconds per pixel, by default 1. If set to 1, then sigma is in pixels.

    Returns
    -------
    np.ndarray
        Convolved image as a 2D array.
    """
    from scipy.ndimage import gaussian_filter
    sigma_pxl = sigma / pixel2arcsec
    return gaussian_filter(image_array2d, sigma=sigma_pxl)


def get_optimal_kernel(image_array2d:np.ndarray, reference_array2d:np.ndarray) -> float:
    """
    For a given reference image and science image, find the optimal gaussian kernel sigma to best match the reference image
    onto the science image, using lse minimization. Image and reference are assumed to be CENTERED relative to one another.
    
    Parameters
    ----------
    image_array2d : np.ndarray
        2D array of the science image. Must be in flux/pxl units!
    reference_array2d : np.ndarray
        2D array of the reference image.
        
    Returns
    -------
    sigma : float
        Optimal gaussian kernel sigma (pixels). If positive, the reference image must be convolved to match the science image.
        If negative, the science image must be convolved to match the reference image.
    """
    # first apply background subtraction to both
    from .bkgsub_utils import remove_background
    image_array2d = remove_background(image_array2d)
    reference_array2d = remove_background(reference_array2d)
    
    def loss_function(sigma):
        if sigma == 0:
            convolved_image = image_array2d
            convolved_reference = reference_array2d
        elif sigma > 0:
            convolved_reference = convolve_image(reference_array2d, sigma)
            convolved_image = image_array2d
        else:
            convolved_image = convolve_image(image_array2d, np.abs(sigma))
            convolved_reference = reference_array2d
        residuals = 0.5 * (apply_rdi(convolved_image, convolved_reference) + apply_rdi(convolved_reference, convolved_image)) # keep it symetrical!
        return np.sum(residuals**2)
    
    initial_sigma = 0  # initial guess: no difference between PSFs 
    result = minimize(lambda params: loss_function(params[0]), initial_sigma, method='Powell')
    sigma_opt = result.x[0]
    lse_min = result.fun

    with Message(f"Optimal kernel sigma found: sigma = {cstr(sigma_opt, format_spec = '.2f').green()} px", "#"):
        Message.print(f"LSE: {lse_min:.2e}")
    return sigma_opt




