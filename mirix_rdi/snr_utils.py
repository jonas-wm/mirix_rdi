

import numpy as np
from scipy.signal import fftconvolve
from .psf_utils import get_psf
from oakley import *
from .fft_utils import shift_image, find_star_position
from .plot_utils import get_r_arcsec, get_xy_arcsec


# ------------- #
# !-- Utils --! #
# ------------- #

# let's cache the generated PSF so that we don't have to re-generate it every time
kernel_psfs = {}

def _get_kernel(psf_or_filter):
    """
    If a 2D PSF is provided (2D array), it will be returned normalized.
    """
    
    if isinstance(psf_or_filter, str):
        if psf_or_filter in kernel_psfs:
            return kernel_psfs[psf_or_filter]
        psf = get_psf(psf_or_filter, _remove_coronographic_mask=True, fov=255, pixel_to_arcsec_scale=1)
        # needed to be centered and odd-sized for convolution!
        psf /= np.sum(psf)  # normalize to 1, since we do a mean!
        kernel_psfs[psf_or_filter] = psf
    else:
        psf = psf_or_filter
        psf = psf / np.sum(psf)
    return psf


def get_radial_profile(image_array2d:np.ndarray, star_array2d:np.ndarray = None, r_array:np.ndarray = None, aggregate_func=np.std, pixel2arcsec:float = 0.11, stop_at_edge:bool = True, bin_size:float = 1) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the radial profile of a 2D image array using a specified aggregation function. 

    Parameters
    ----------
    image_array2d : np.ndarray
        2D image array from which to compute the radial profile.
    star_array2d : np.ndarray, optional
        2D image array of the star for centering purposes. If None, assumes the star is at the center of the image (default is None).
    r_array : np.ndarray, optional
        1D array of radial distances bins for the radial profile estimation (in arcseconds). If None, the pixel scale defines the bins (default is None).
    aggregate_func : function, optional
        Function to aggregate pixel values at each radius (default is np.std). Must take a 1D array as input and return a single value. Must be intensive (e.g., np.mean, np.median, np.std, but not something proportional to the number of pixels in the bin).
    pixel2arcsec : float, optional
        Pixel scale (in arcseconds/pixel) to convert pixel radii to arcseconds (default is 0.11).
    stop_at_edge : bool, optional
        If True, stops the radial profile at the edge of the image (default is True). Helps avoiding corner effects.
    bin_size : float, optional
        Size of the radial bins relative to pixel scale. By default 1 (i.e., bins of 1 pixel2arcsec).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        radii and corresponding aggregated values.
    """
    # 0. Find star position
    if star_array2d is not None:
        x, y = find_star_position(star_array2d, centered=True, pixel2arcsec=pixel2arcsec)
    else:
        x, y = 0.0, 0.0  # assume centered
    
    # 1. Get radial distance value for each pixel
    R = get_r_arcsec(image_array2d, pixel2arcsec=pixel2arcsec, star_pos_arcsec=(x, y))
    
    # 2. Sort pixels by radius
    r_flat = R.flatten()
    img_flat = image_array2d.flatten()
    sort_indices = np.argsort(r_flat)
    r_sorted = r_flat[sort_indices]
    img_sorted = img_flat[sort_indices]
    
    # stop r_sorted at edge of image
    x_arr, y_arr = get_xy_arcsec(image_array2d)
    x_arr -= x
    y_arr -= y
    r_image_edge = np.min([np.abs(x_arr).max(), np.abs(y_arr).max()])  # in arcseconds
    if stop_at_edge:
        max_r = r_image_edge
    else:
        max_r = r_sorted[-1]
    
    
    # 3. Define radial bins
    if r_array is None:
        r_bins = np.arange(
            pixel2arcsec *1.5 * bin_size, max_r, pixel2arcsec * bin_size # skip first pixels, this is the star,we don't care anyway
        )
        r_bins = np.concatenate(([0.0], r_bins))
    else:
        r_bins = r_array
    r_bin_centers = 0.5 * (r_bins[:-1] + r_bins[1:])
    
    # 4. Compute radial profile
    radial_profile = [
        aggregate_func(
            img_sorted[
                (r_sorted >= r_bin_left) & (r_sorted < r_bin_right)
            ]
        ) for r_bin_left, r_bin_right in zip(r_bins[:-1], r_bins[1:])
    ]
    return r_bin_centers, np.array(radial_profile)


def get_radial_profile_2D(r_arcsec:np.ndarray, profile_1d:np.ndarray, image_array2d:np.ndarray, pixel2arcsec:float = 0.11) -> tuple[np.ndarray, np.ndarray]:
    """
    Create a 2D radial profile image from a 1D radial profile. This can be applied to contrast curves.

    Parameters
    ----------
    r_arcsec : np.ndarray
        1D array of radial distances (in arcseconds).
    profile_1d : np.ndarray
        1D array of profile values corresponding to r_arcsec.
    image_array2d : np.ndarray
        2D image array to define the shape of the output profile.
    pixel2arcsec : float, optional
        Pixel scale (in arcseconds/pixel), by default 0.11.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        2D array with the x,y coordinates (in arcseconds) and the corresponding 2D profile values. Apply flatten() to get 1D arrays.
    """
    # 1. Get the x,y arcsec coordinates
    XX, YY = get_xy_arcsec(image_array2d, pixel2arcsec=pixel2arcsec, meshgrid=True)
    RR = np.sqrt(XX**2 + YY**2)
    
    # 2. Loop over all pixels and assign value by interpolating the 1D profile (nan if outside range)
    profile_2d = np.full_like(RR, np.nan)
    profile_2d = np.interp(RR, r_arcsec, profile_1d, left = profile_1d[0], right=np.nanmedian(profile_1d))
    
    # 3. Create the coordinates array
    coords_2d = np.stack((XX, YY), axis=-1)  # shape (ny, nx, 2)
    return coords_2d, profile_2d




# ------------------- #
# !-- Noise Level --! #
# ------------------- #

def get_noise_map(
    image_array2d: np.ndarray,
    psf_or_filter:np.ndarray|str,
    target_mask:np.ndarray = None,
    weights: np.ndarray | None = True,
    input_is_noise_map: bool = False
) -> np.ndarray:
    """
    Calculate the noise map for an image, for SNR calculations. 
    
    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image. From this image, the local noise is estimated by calculating the
        azimutal standard deviation profile.
    psf_or_filter : np.ndarray or str
        The PSF kernel used for the convolution in the SNR calculation.
    target_mask : np.ndarray, optional
        2D boolean array representing the target. It will get masked out in order not to bias the noise estimate.
        If None, no masking will be applied. By default None.
    weights : np.ndarray | None, optional
        2D array representing the weights used for the variance-weighted convolution in the SNR calculation.
        If None (or False), no variance-weighting will be applied (the weights will be ones). If True, the weights will be computed as
        the inverse of the local noise estimate (i.e., rp2d**(-2)). By default None.
    input_is_noise_map : bool, optional
        Wether the provided image_array2d is already a noise map. If True, the local noise estimation step will
        be skipped and the provided image will be used directly as noise map. This is useful if you want to provide
        a custom noise map, or avoid redundant computation. By default False.
    
    Returns
    -------
    np.ndarray
        2D array representing the noise map of the image. This is the santard deviation of the signal estimator.
    
    Notes
    -----
    The signal estimator is defined as:
    ```
    S = convolve((W * I), PSF)
    Var(S) = convolve((W^2 * Var(I)), PSF^2)
    ```
    with `W` the weights used (should correspond to 1/Var(I) for optimal SNR), `I` the input image and
    `Var(I)` the square of the noise map.
    In this function, `Var(S)` is computed.
    """
    if target_mask is None:
        target_mask = np.zeros_like(image_array2d, dtype=bool)
    
    # 1. Get kernel
    psf = _get_kernel(psf_or_filter)
    
    # 2. Get local noise estimate
    if input_is_noise_map:
        rp2d = image_array2d
    else:
        r, rp = get_radial_profile(np.where(target_mask, np.nan, image_array2d), aggregate_func=np.nanstd, bin_size = 3)
        r, rp2d = get_radial_profile_2D(r, rp, image_array2d) # rp2d is sigma
    
    # 3. Get the weights for the variance-weighted convolution
    if weights is None or weights is False:
        variance_weights = np.ones_like(image_array2d)
    elif weights is True:
        variance_weights = rp2d**(-2)
    else:
        variance_weights = weights
        
    # 4. Generate noise map by convolving local noise with PSF
    variance_map = rp2d**2
    noise_map = np.sqrt(fftconvolve(variance_weights**2 * variance_map, psf**2, mode='same'))
    return noise_map



# -------------- #
# !-- Signal --! #
# -------------- #

def get_signal_map(
    image_array2d: np.ndarray,
    psf_or_filter:np.ndarray|str,
    target_mask:np.ndarray = None,
    weights: np.ndarray | bool | None = True
) -> np.ndarray:
    """
    Calculate the signal map of an image by convolving it with the PSF. This is NOT the SNR map,
    to obtain the SNR map one must first divide by the noise map.
    
    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image. From this image, the local noise is estimated by calculating the
        azimutal standard deviation profile.
    psf_or_filter : np.ndarray or str
        Either a 2D array representing the PSF kernel or a string representing the filter name (e.g., "F1065C" or "F1500W") to compute the PSF.
        If a PSF is provided, it will be used directly for convolution, without any normalization.
    target_mask : np.ndarray, optional
        2D boolean array representing the target. It will get masked out in order not to bias the noise estimate.
        If None, no masking will be applied. By default None. This is only used if weights is True, since the weights
        are computed from the local noise estimate, which can be biased by the presence of the target.
    weights : np.ndarray | bool | None, optional
        2D array representing the weights used for the variance-weighted convolution in the SNR calculation.
        If None (or False), no variance-weighting will be applied (the weights will be ones). If True, the weights will be computed as
        the inverse of the local noise estimate (i.e., rp2d**(-2)), which is the mathematical optimal choice. By default None.

    Returns
    -------
    np.ndarray
        2D array representing the SNR map of the image.
    
    Notes
    -----
    The signal estimator is defined as:
    ```
    S = convolve((W * I), PSF)
    Var(S) = convolve((W^2 * Var(I)), PSF^2)
    ```
    with `W` the weights used (should correspond to 1/Var(I) for optimal SNR), `I` the input image and
    `Var(I)` the square of the noise map.
    In this function, `S` is computed.
    """
    if target_mask is None:
        target_mask = np.zeros_like(image_array2d, dtype=bool)
    
    # 1. Get kernel
    psf = _get_kernel(psf_or_filter)

    # 2. Subtract azimutal mean
    r, mean_profile = get_radial_profile(
        np.where(target_mask, np.nan, image_array2d),
        aggregate_func=np.nanmedian,  # or np.nanmedian for robustness
        bin_size=5 # i guess psf have approx this size...
    )
    _, mean_2d = get_radial_profile_2D(r, mean_profile, image_array2d)
    image_array2d = image_array2d - mean_2d
    
    # 3. Get the weights for the variance-weighted convolution
    if weights is None or weights is False:
        variance_weights = np.ones_like(image_array2d)
    elif weights is True:
        r, rp = get_radial_profile(np.where(target_mask, np.nan, image_array2d), aggregate_func=np.nanstd, bin_size = 3)
        r, rp2d = get_radial_profile_2D(r, rp, image_array2d)
        variance_weights = rp2d**(-2)
    else:
        variance_weights = weights
    
    # 4. Generate signal map by convolving the image with PSF
    signal_map = fftconvolve(variance_weights * image_array2d, psf, mode='same')
    return signal_map


# ----------- #
# !-- SNR --! #
# ----------- #

def get_snr(
    image_array2d: np.ndarray,
    psf_or_filter:np.ndarray|str,
    target_mask:np.ndarray = None,
    weights: np.ndarray | bool | None = True
):
    """
    Calculate the SNR map of an image (residuals).
    
    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image. From this image, the local noise is estimated by calculating the
        azimutal standard deviation profile. The signal is computed by convolving the image with the PSF.
    psf_or_filter : np.ndarray or str
        Either a 2D array representing the PSF kernel or a string representing the filter name (e.g., "F1065C" or "F1500W") to compute the PSF.
        If a PSF is provided, it will be normalized to 1 and used for convolution.
    target_mask : np.ndarray, optional
        2D boolean array representing the target. It will get masked out in order not to bias the noise estimate.
        If None, no masking will be applied. By default None. This is only used if weights is True, since the weights
        are computed from the local noise estimate, which can be biased by the presence of the target.
    weights : np.ndarray | bool | None, optional
        2D array representing the weights used for the variance-weighted convolution in the SNR calculation.
        If None (or False), no variance-weighting will be applied (the weights will be ones). If True, the weights will be computed as
        the inverse of the local noise estimate (i.e., rp2d**(-2)), which is the mathematical optimal choice. By default True.
    
    Returns
    -------
    np.ndarray
        2D array representing the SNR map of the image.
    
    Notes
    -----
    The signal estimator is defined as:
    ```
    S = convolve((W * I), PSF)
    Var(S) = convolve((W^2 * Var(I)), PSF^2)
    SNR = S / sqrt(Var(S))
    ```
    with `W` the weights used (should correspond to 1/Var(I) for optimal SNR), `I` the input image and
    `Var(I)` the square of the noise map.
    In this function, `SNR` is computed.
    
    """
    signal_map = get_signal_map(image_array2d, psf_or_filter, target_mask, weights)
    noise_map = get_noise_map(image_array2d, psf_or_filter, target_mask, weights)
    snr_map = signal_map / noise_map
    return snr_map

# ------------------------ #
# !-- Detection Limits --! #
# ------------------------ #

def get_detlim_map(
    image_array2d: np.ndarray,
    psf_or_filter:np.ndarray|str,
    weights: np.ndarray | bool | None = True,
    input_is_noise_map: bool = False,
    n_sigmas:int = 5
) -> np.ndarray:
    """
    Calculate the detection limit map for an image, for SNR calculations. 
    
    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image. From this image, the local noise is estimated by calculating the
        azimutal standard deviation profile.
    psf_or_filter : np.ndarray or str
        The PSF kernel used for the convolution in the SNR calculation. Will be automatically normalized to 1.
    target_mask : np.ndarray, optional
        2D boolean array representing the target. It will get masked out in order not to bias the noise estimate.
        If None, no masking will be applied. By default None.
    weights : np.ndarray | None, optional
        2D array representing the weights used for the variance-weighted convolution in the SNR calculation.
        If None (or False), no variance-weighting will be applied (the weights will be ones). If True, the weights will be computed as
        the inverse of the local noise estimate (i.e., rp2d**(-2)). By default None.
    input_is_noise_map : bool, optional
        Wether the provided image_array2d is already a noise map. If True, the local noise estimation step will
        be skipped and the provided image will be used directly as noise map. This is useful if you want to provide
        a custom noise map, or avoid redundant computation. By default False.
    n_sigmas : int, optional
        The number of sigmas for the detection limit. By default 5. Simply a multiplicative factor.
    
    Returns
    -------
    np.ndarray
        2D array representing the noise map of the image. This is the santard deviation of the signal estimator.
    
    Notes
    -----
    The signal estimator is defined as:
    ```
    S = convolve((W * I), PSF) = A (convolve(W, PSF**2)) if I = A PSF_shifted
    Var(S) = convolve((W^2 * Var(I)), PSF^2)
    A_nsigmas = n_sigmas * noise_map / (convolve(W, PSF**2))
    ```
    with `W` the weights used (should correspond to 1/Var(I) for optimal SNR), `I` the input image and
    `Var(I)` the square of the noise map.
    
    The image is expected to not contain any source, as this would bias the noise estimates.
    """
    # 1. Get kernel
    psf = _get_kernel(psf_or_filter)
    
    # 2. Get local noise estimate
    if input_is_noise_map:
        noise_map = image_array2d
    else:
        r, rp = get_radial_profile(np.where(np.isnan(image_array2d), np.nan, image_array2d), aggregate_func=np.nanstd, bin_size = 3)
        r, rp2d = get_radial_profile_2D(r, rp, image_array2d) # rp2d is sigma
        noise_map = rp2d

    # 3. Get the weights for the variance-weighted convolution
    if weights is None or weights is False:
        variance_weights = np.ones_like(image_array2d)
    elif weights is True:
        variance_weights = rp2d**(-2)
    else:
        variance_weights = weights
    
    # 4. Generate noise map
    noise_map = get_noise_map(
        noise_map,
        psf_or_filter=psf,
        weights=variance_weights,
        input_is_noise_map=True
    )
    # 5. Get detection limit map
    convolved_weights = fftconvolve(variance_weights, psf**2, mode='same')
    detlim_map = n_sigmas * noise_map / convolved_weights
    return detlim_map
    
    
def get_detlim_curve(
    detlim_map: np.ndarray,
    pixel2arcsec: float = 0.11,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Performs a simple azimutal median to get a 1D detection limit curve.

    Parameters
    ----------
    detlim_map : np.ndarray
        2D array representing the detection limit map of the image. This is the santard deviation of the signal estimator.
    
    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        radii and corresponding detection limit values.
    """
    return get_radial_profile(
        detlim_map,
        aggregate_func=np.nanmedian,
        pixel2arcsec=pixel2arcsec
    )


# -------------------- #
# !-- Aperture SNR --! #
# -------------------- #

# just for comparison

def get_aperture_snr(
    image_array2d: np.ndarray,
    target_mask:np.ndarray = None,
    aperture_radius_pixels:float = 1.0
):
    """
    Calculate the SNR of an image by summing flux inside an aperture and estimating
    the noise from the azimutal standard deviation profile.
    """
    # 1. Get aperture radius
    #lamda_over_D = FilterProfileMIRI(filter).get_lambda_over_D()
    
    # 2. Define aperture kernel
    psf = np.ones((255, 255), dtype=float)
    RR = get_r_arcsec(psf, pixel2arcsec=1.0)
    kernel = (RR <= aperture_radius_pixels).astype(float)
    
    signal = fftconvolve(image_array2d, kernel, mode='same')
    
    # compute the noise map
    r, rp = get_radial_profile(np.where(target_mask, np.nan, image_array2d), aggregate_func=np.nanstd, bin_size = 3)
    r, rp2d = get_radial_profile_2D(r, rp, image_array2d) # rp2d is sigma
    noise_map = fftconvolve(rp2d**2, kernel**2, mode='same')**0.5
    
    snr_map = signal / noise_map
    return snr_map






