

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


def remove_bad_pixels(image_array2d:np.ndarray, threshold:float = 4, window_size:int = 5) -> np.ndarray:
    """
    Identifies bad pixels and replaces by nan values. Use `fill_nans_image` next to apply RDI or PCA.
    
    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image.
    threshold : float, optional
        Threshold in number of standard deviations to identify bad pixels, by default 4.
    window_size : int, optional
        Size of the window used to compute the mean and std (std over all pixels inside square of size x size), by default 5.
    
    Returns
    -------
    np.ndarray
        Image with bad pixels replaced by NaN values.
    """
    assert threshold > 0, "Threshold must be positive!"
    assert isinstance(window_size, int) and window_size % 2 == 1, "window_size must be an odd integer!"
    assert image_array2d.ndim == 2, "Input image must be a 2D array!"

    image_array2d = image_array2d.copy() # to avoid modifying the original image
    bad_pixel_mask = np.isnan(image_array2d)

    while True:
        # 1. Create shifted images
        half_window = window_size // 2
        shifted_images = [
            np.roll(image_array2d, shift=(i,j), axis=(-2, -1))
            for i in range(-half_window, half_window + 1)
            for j in range(-half_window, half_window + 1)
        ]
        # exclude pixel 0, 0
        shifted_images.pop(len(shifted_images) // 2)

        # 2. Compute mean and std images
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mean_image = np.nanmean(shifted_images, axis=0)
            std_image = np.nanstd(shifted_images, axis=0, ddof=1)

        # 3. Identify bad pixels
        deviation_image = (image_array2d - mean_image) / std_image
        anomaly_mask = np.abs(deviation_image) > threshold

        if not np.any(anomaly_mask):
            break

        bad_pixel_mask = bad_pixel_mask | anomaly_mask
        image_array2d[anomaly_mask] = np.nan

    return image_array2d



def fill_nans_image(image_array2d:np.ndarray, window_size:int = 5, repeat:bool = True) -> np.ndarray:
    """
    Removes NaN values from a 2D image by applying a generic filter that replaces NaNs with the mean of surrounding pixels.
    
    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image with potential NaN values. Can actually be any shape, and the last two dimensions
        will be considered as the 2D image dimensions.
    window_size : int, optional
        Size of the window used to compute the mean of surrounding pixels, by default 5.
    repeat : bool, optional
        If True, the process will be repeated until no NaN values remain. If False,
        it will be applied only once, by default True.
    
    Notes
    -----
    Actually, works for 3d or Nd arrays, as long as the last two dimensions are the 2D image dimensions. The filter will be applied to each 2D image independently.
    """
    if window_size % 2 == 0:
        raise ValueError("window_size must be an odd integer!")
    half_window = window_size // 2
    
    # 1. Find all bad pixels
    bad_pixels = np.isnan(image_array2d)

    # 2. Loop if repeat is True
    if repeat:
        while np.any(bad_pixels):
            image_array2d = fill_nans_image(image_array2d, window_size=window_size, repeat=False)
            bad_pixels = np.isnan(image_array2d)
        return image_array2d

    # 3. Shift everyone around
    shifted_images = [
        np.roll(image_array2d, shift=(i,j), axis=(-2, -1))
        for i in range(-half_window, half_window + 1)
        for j in range(-half_window, half_window + 1)
    ]

    # 4. Average out
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        averaged_image = np.nanmedian(shifted_images, axis=0)

    # 5. Fill bad pixels
    filled_image = image_array2d.copy()
    filled_image[bad_pixels] = averaged_image[bad_pixels]
    return filled_image

# -------------- #
# !-- Shifts --! #
# -------------- #

def shift_image(image_array2d:np.ndarray, dx:float, dy:float, no_subpix:bool = False) -> np.ndarray:
    """
    Shift an image by (dx, dy) using cubic spline interpolation, to avoid shape issues related to interpolation.
    
    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image to be shifted. Can actually be 3D or more, in which case the last two dimensions
        will be considered as the 2D image dimensions, and the shift will be applied to each 2D image independently.
    dx : float
            Shift in x direction (pixels).
    dy : float
        Shift in y direction (pixels).
    no_subpix : bool, optional
        If True, uses np.roll for integer shifts only (no subpixel accuracy), by default False.

    Returns
    -------
    np.ndarray
        Shifted image as a 2D array.
    """
    # 0. Record input shape and make it at most 3d
    original_shape = image_array2d.shape
    image_array2d = image_array2d.reshape(-1, *original_shape[-2:]) 

    # 1. For the integer part of the shift, use np.roll
    int_dx = int(np.round(dx))
    int_dy = int(np.round(dy))
    shifted_image = np.roll(image_array2d, shift=(int_dy, int_dx), axis=(-2, -1))
    if no_subpix:
        shifted_image = shifted_image.reshape(original_shape)
        return shifted_image
    
    # 2. For the fractional part of the shift, use cubic interpolation
    dx = dx - int_dx
    dy = dy - int_dy
    shifted_image = shift(shifted_image, shift=(0, dy, dx), order=3, mode='wrap')

    # 3. Reshape back to original shape
    shifted_image = shifted_image.reshape(original_shape)
    return shifted_image
    

def rotate_image(image_array2d: np.ndarray, angle_deg: float, keep_shape: bool = True, fill_value: float = np.nan) -> np.ndarray:
    """
    Rotate a 2D image by a given angle using cubic interpolation of pixels.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image to be rotated.
    angle_deg : float
        Rotation angle in degrees. Positive values correspond to counter-clockwise rotation.
    keep_shape : bool, optional
        If True, the output image will have the same shape as the input image. If False
        the output image will be resized to fit the entire rotated image, and missing
        pixels will be filled with the specified fill_value. Default is True.
    fill_value : float, optional
        Value to fill in the missing pixels when keep_shape is False. Default is np.nan.

    Returns
    -------
    np.ndarray
        Rotated image as a 2D array.
    """
    from scipy.ndimage import rotate
    return rotate(
        image_array2d, angle=-angle_deg, reshape= not keep_shape, order=3, mode="constant", cval=fill_value, axes=(-2, -1)
    )



def apply_rdi(
    image_array2d:np.ndarray,
    reference_array2d:np.ndarray,
    mask: np.ndarray = None,
    allow_intercept:bool = True,
    metadata: dict = {}
) -> np.ndarray:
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
    metadata : dict, optional
        A dictionary to store the computed scale and intercept values. If provided, the function will update this dictionary in place.

    Returns
    -------
    np.ndarray
        RDI-processed image as a 2D array.

    Notes
    -----
    The metadata dictionary will be updated with the following keys:
    - "scale": the scaling factor used for the reference image.
    - "intercept": the intercept used for the reference image.
    - "coeffs": same as scale.
    """

    if isinstance(reference_array2d, list):
        assert len(reference_array2d) == 1, "If reference_array2d is a list, it must contain exactly one reference image (a 2d array)!"
        reference_array2d = reference_array2d[0]

    scale, intercept = get_rdi_params(image_array2d, reference_array2d, mask=mask, allow_intercept=allow_intercept)
    metadata["scale"] = scale
    metadata["intercept"] = intercept
    metadata["coeffs"] = np.array([scale])
    
    return image_array2d - (scale * reference_array2d + intercept)


def get_rdi_params(
    image_array2d:np.ndarray,
    reference_array2d:np.ndarray,
    mask: np.ndarray = None,
    allow_intercept:bool = True
) -> tuple[float, float]:
    """
    Get the optimal scaling factor and intercept for Reference Differential Imaging (RDI) by minimizing the residuals.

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
    scale_factor : float
        Optimal scaling factor for RDI.
    intercept : float
        Optimal intercept for RDI.

    Notes
    -----
    The function `apply_rdi` basically applies:
    ```python
    residuals = image_array2d - scale_factor * reference_array2d - intercept
    ```
    """
    if mask is None:
        mask = np.ones_like(image_array2d, dtype=bool)

    if allow_intercept:
        image_mean, reference_mean = np.nanmean(image_array2d[mask]), np.nanmean(reference_array2d[mask])
        image_array2d = image_array2d - image_mean
        reference_array2d = reference_array2d - reference_mean

    scale_factor = np.nansum(image_array2d[mask] * reference_array2d[mask]) / np.nansum(reference_array2d[mask]**2)
    intercept = intercept = image_mean - scale_factor * reference_mean if allow_intercept else 0.0

    return scale_factor, np.nanmedian(intercept)


def get_optimal_shift(image_array2d:np.ndarray, reference_array2d:np.ndarray, max_shift:float = None, auto_initialize:bool = True) -> tuple[float, float]:
    """
    For a given reference image and science image, find the optimal shift (dx, dy) to best center the reference image
    onto the science image, using lse minimization (after removing background).
    
    Parameters
    ----------
    image_array2d : np.ndarray
        2D array of the science image, onto which the reference image will be aligned.
    reference_image : np.ndarray
        2D array of the reference image, to be shifted.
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
    # 1. Crop to max_shit*2 x max_shift*2
    if max_shift is not None:
        if image_array2d.shape[0] > max_shift * 2 and image_array2d.shape[1] > max_shift * 2:
            crop_shape = max_shift * 2 - image_array2d.shape[0] % 2, max_shift * 2 - image_array2d.shape[1] % 2
            image_array2d = crop_to(image_array2d, crop_shape)
            reference_array2d = crop_to(reference_array2d, crop_shape)

    assert not np.any(np.isnan(reference_array2d)), "Reference image contains NaN values! Please fill them before alignment."
    from .bkgsub_utils import remove_background
    # replace images by background subtracted images
    image_array2d = remove_background(image_array2d)
    reference_array2d = remove_background(reference_array2d)
    
    # initilal guess: maximal pixel
    if auto_initialize:
        y_image, x_image = np.unravel_index(np.nanargmax(image_array2d), image_array2d.shape)
        y_ref, x_ref = np.unravel_index(np.nanargmax(reference_array2d), reference_array2d.shape)
        initial_dx = x_image - x_ref
        initial_dy = y_image - y_ref
        initial_guess = initial_dx, initial_dy # dx, dy, intercept
    else:
        initial_guess = (0, 0)

    if max_shift is not None:
        initial_dx, initial_dy = initial_guess
        if np.abs(initial_dx) > max_shift or np.abs(initial_dy) > max_shift:
            initial_guess = (0, 0)
    
    
    def loss_function(dx, dy):
        shifted_reference = shift_image(reference_array2d, dx, dy)
        residuals = 0.5 * (apply_rdi(image_array2d, shifted_reference) + apply_rdi(shifted_reference, image_array2d)) # keep it symetrical!
        return np.nansum(residuals**2)
    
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


def center_image(image_array2d:np.ndarray, no_subpix:bool = False) -> np.ndarray:
    """
    Center a PSF image by finding the best position for a gaussian fit. Then applies `shift_image` with optimal parameters.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image to be centered.
    no_subpix : bool, optional
        If True, uses np.roll for integer shifts only (no subpixel accuracy), by default False.

    Returns
    -------
    np.ndarray
        Centered image as a 2D array.
    """
    dx, dy = find_star_position(image_array2d, centered=True)
    centered_image = shift_image(image_array2d, -dx, -dy, no_subpix)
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
    assert not np.any(np.isnan(reference_array2d)), "Reference image contains NaN values! Please fill them before alignment."
    assert reference_array2d.shape == image_array2d.shape, f"Reference and science images must have the same shape! Got {reference_array2d.shape} and {image_array2d.shape}"
    assert image_array2d.ndim == 2, f"Input images must be 2D arrays! Got {image_array2d.shape}."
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

def _get_shape_from(shape: tuple[int, int] | int | np.ndarray) -> tuple[int, int]:
    if isinstance(shape, int):
        return (shape, shape)
    if isinstance(shape, np.ndarray):
        if shape.ndim == 1:
            shape = tuple(shape)
        else:
            shape = tuple(shape.shape)
    if isinstance(shape, tuple):
        assert len(shape) >= 2, f"Shape must be a tuple of at least 2 elements. Got {shape}."
        return shape[-2:]
    raise ValueError(f"Unxepected type for shape: {type(shape)}. Expected tuple, int, or numpy array.")


def crop_to(image_array2d: np.ndarray, shape:tuple[int]) -> np.ndarray:
    """
    Crop a 2D image to a given shape, centered on the image center.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image to be cropped. Can actually be any shape, and the last two dimensions will be considered as the 2D image dimensions.
    shape : tuple[int]
        Desired shape of the output image (ny, nx). Must be smaller than the input image shape, and respect
        the same parity (even or odd) as the input image shape, for each dimension.
        Shape can also be given as an integer (square shape) or a numpy array.
    
    Returns
    -------
    np.ndarray
        Cropped image as a 2D array.
    """
    shape = _get_shape_from(shape)

    assert (image_array2d.shape[-1] % 2) == (shape[-1] % 2) and (image_array2d.shape[-2] % 2) == (shape[-2] % 2), f"Desired shape must have the same parity as the input image shape! Got {shape} and {image_array2d.shape[-2:]}"

    x_start = (image_array2d.shape[-1] - shape[-1]) // 2
    x_end = x_start + shape[-1]
    y_start = (image_array2d.shape[-2] - shape[-2]) // 2
    y_end = y_start + shape[-2]

    if x_start < 0:
        x_start = 0
        x_end = shape[-1]+1
    if y_start < 0:
        y_start = 0
        y_end = shape[-2]+1

    return image_array2d[..., y_start:y_end, x_start:x_end]


def pad_to(image_array2d: np.ndarray, shape:tuple[int], fill_value:float = 0) -> np.ndarray:
    """
    Pad a 2D image to a given shape, centered on the image center.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image to be padded. Can actually be any shape, and the last two dimensions will be considered as the 2D image dimensions.
    shape : tuple[int]
        Desired shape of the output image (ny, nx). Must be larger than the input image shape, and respect
        the same parity (even or odd) as the input image shape, for each dimension.
        Shape can also be given as an integer (square shape) or a numpy array.
    fill_value : float, optional
        Value to fill in the padded pixels. Default is 0.
    
    Returns
    -------
    np.ndarray
        Padded image as a 2D array.
    """
    shape = _get_shape_from(shape)
            
    # 1. Check inputs
    assert image_array2d.ndim >= 2, "Image must have at least 2 dimensions"
    # check parity
    assert (image_array2d.shape[-1] % 2) == (shape[-1] % 2), f"Image width {image_array2d.shape[-1]} and grid width {shape[-1]} must have the same parity"
    assert (image_array2d.shape[-2] % 2) == (shape[-2] % 2), f"Image height {image_array2d.shape[-2]} and grid height {shape[-2]} must have the same parity"

    # 2. Compute padding sizes
    x_pad_left = (shape[-1] - image_array2d.shape[-1]) // 2
    x_pad_right = shape[-1] - image_array2d.shape[-1] - x_pad_left
    y_pad_top = (shape[-2] - image_array2d.shape[-2]) // 2
    y_pad_bottom = shape[-2] - image_array2d.shape[-2] - y_pad_top

    if x_pad_left < 0:
        x_pad_left = 0
        x_pad_right = 0
    if y_pad_top < 0:
        y_pad_top = 0
        y_pad_bottom = 0
    
    # 3. Pad the image
    return np.pad(image_array2d, ((0, 0),) * (image_array2d.ndim - 2) + ((y_pad_top, y_pad_bottom), (x_pad_left, x_pad_right)), mode='constant')


def adjust_to(image_array2d: np.ndarray, shape:tuple[int], fill_value:float = 0) -> np.ndarray:
    """
    Applies successively `crop_to` and `pad_to` so that the image
    has the desired shape, centered on the image center.
    """
    return pad_to(crop_to(image_array2d, shape), shape, fill_value=fill_value)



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




