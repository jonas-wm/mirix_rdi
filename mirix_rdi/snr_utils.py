

import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import median_abs_deviation
from .psf_utils import get_psf
from oakley import *
from .fft_utils import shift_image, find_star_position
from .rgrid import RGrid
from scipy.stats import norm
from typing import Literal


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
        psf = get_psf(psf_or_filter, _remove_coronographic_mask=True, fov_pixels=255)
        # needed to be centered and odd-sized for convolution!
        psf /= np.sum(psf)  # normalize to 1, since we do a mean!
        kernel_psfs[psf_or_filter] = psf
    else:
        psf = psf_or_filter
        psf = psf / np.sum(psf)
    return psf

def nanmedstd(arr: np.ndarray, axis=None) -> np.ndarray:
    """
    Returns an estimate of the standard deviation robust to outliers.
    """
    return median_abs_deviation(
        arr, axis=axis, nan_policy='omit', scale='normal'
    )


def get_radial_profile(
    image_array2d:np.ndarray,
    aggregate_func=nanmedstd,
    pixel2arcsec:float = 0.11,
    stop_at_edge:bool = True,
    bin_size:float = 3,
    bin_subdivision:int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the radial profile of a 2D image array using a specified aggregation function. 

    Parameters
    ----------
    image_array2d : np.ndarray
        2D image array from which to compute the radial profile.
    aggregate_func : function, optional
        Function to aggregate pixel values at each radius (default is nanmedstd). Must take a 1D array as input and return a single value. Must be intensive (e.g., np.mean, np.median, np.std, but not something proportional to the number of pixels in the bin).
    pixel2arcsec : float, optional
        Pixel scale (in arcseconds/pixel) to convert pixel radii to arcseconds (default is 0.11).
    stop_at_edge : bool, optional
        If True, stops the radial profile at the edge of the image (default is True). Helps avoiding corner effects.
    bin_size : float, optional
        Size of the radial bins. By default 2 (i.e., bins of 2 pixels).
        Allways in pixels.
    bin_subdivision : int, optional
        Number of subdivision in each bin. It means that the aggregation
        will be performed on `bin_subdivision` overlapping sub-bins of size `bin_size`, and the final value will be the mean of these sub-bins.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        radii in units defined by `pixel2arcsec`,
        and corresponding aggregated values.
    
    Notes
    -----
    The star is assumed to be at the center of the image.
    """
    assert bin_subdivision <= bin_size, "bin_subdivision must be smaller than bin_size, otherwise subdivision of less than 1 pixel might exist."
    # 1. Get the grid in pixels
    rgrid = RGrid.from_image(image_array2d).to_pixel()

    # 2. Define the bins
    max_radius = np.max(rgrid.rr) if not stop_at_edge else np.min([np.abs(rgrid.xx).max(), np.abs(rgrid.yy).max()])
    r_bins_left = np.arange(0, max_radius-bin_size, bin_size/bin_subdivision)
    r_bins_right = r_bins_left + bin_size # they overlap!
    r_bin_centers = 0.5 * (r_bins_left + r_bins_right)
    r_bin_centers[0] = 0.0  # set the first bin center to 0

    # 3. Compute the radial profile for each sub-bin
    radial_profile_subbins = [
        aggregate_func(
            image_array2d[
                (rgrid.rr >= r_bin_l) & (rgrid.rr < r_bin_r)
            ]
        ) for r_bin_l, r_bin_r in zip(r_bins_left, r_bins_right)
    ]

    # 4. Return with the correct units
    return r_bin_centers * pixel2arcsec, np.array(radial_profile_subbins)
    



    rgrid = RGrid.from_image(image_array2d).to_pixel()
    # 1. Get radial distance value for each pixel
    R = rgrid.rr * pixel2arcsec  # in arcseconds or pixels
    bin_size = bin_size * pixel2arcsec # convert to arcseconds
    # depending on what is in input
    
    # 2. Sort pixels by radius
    r_flat = R.flatten()
    img_flat = image_array2d.flatten()
    sort_indices = np.argsort(r_flat)
    r_sorted = r_flat[sort_indices]
    img_sorted = img_flat[sort_indices]
    
    # stop r_sorted at edge of image
    x_arr, y_arr = rgrid.xx * pixel2arcsec, rgrid.yy * pixel2arcsec
    r_image_edge = np.min([np.abs(x_arr).max(), np.abs(y_arr).max()])  # in arcseconds
    if stop_at_edge:
        max_r = r_image_edge
    else:
        max_r = r_sorted[-1]
    
    
    # 3. Define radial bins
    if r_array is None:
        r_bins = np.arange(
            0, max_r, bin_size 
        )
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
    rgrid = RGrid.from_image(image_array2d).to_pixel()
    XX, YY = rgrid.xx * pixel2arcsec, rgrid.yy * pixel2arcsec  # in arcseconds
    RR = rgrid.rr * pixel2arcsec  # in arcseconds, radial distance of each pixel
    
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
        r, rp = get_radial_profile(np.where(target_mask, np.nan, image_array2d), aggregate_func=nanmedstd, bin_size = 3)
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
        r, rp = get_radial_profile(np.where(target_mask, np.nan, image_array2d), aggregate_func=nanmedstd, bin_size = 3)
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
        Actually, that has been fixed, this parameter will be removed.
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


def get_snr_correction(
    snr_map: np.ndarray
) -> tuple[float, float]:
    """
    The computation of the SNR map is biased by the fact that the noise
    is correlated between adjacent pixels, due to detector effects or
    the processing of the image (e.g. interpolation after shifts).

    This function corrects the SNR map by fitting for a scaling factor
    (acting multiplicatively one the SNR map) and an additive offset
    (to properly recenter the SNR distribution around 0).

    Parameters
    ----------
    snr_map : np.ndarray
        2D array representing the SNR map of the image.
    
    Returns
    -------
    tuple(float, float)
        The scaling factor and additive offset for the corrected SNR map.
        The correct SNR map should be `snr_map_corrected = (snr_map + offset) / scale`.

    Notes
    -----
    One should include as many pixels as possible here (do not crop the
    image too much), in order not to bias the SNR distribution by the
    presence of sources. What we look for here is correlation in the 
    detector response and processing, which is present on the whole image.

    Detection limits should also be rescaled by the scaling factor.
    The scaling factor corresponds to an underestimated noise level,
    and detection limits are proportional to this noise level.
    """
    # 1. Define the SNR histogram
    snr_bounds = [-3, 3]
    snr_bins = np.linspace(-6, 6, 121)
    snr_centers = 0.5 * (snr_bins[:-1] + snr_bins[1:])
    snr_hist, _ = np.histogram(snr_map.flatten(), bins=snr_bins, density=True)
    mask = (snr_centers >= snr_bounds[0]) & (snr_centers <= snr_bounds[1])

    # 2. Define the target gaussian
    gaussian_target = 1 / (np.sqrt(2 * np.pi)) * np.exp(-0.5 * snr_centers**2)

    # 3. Define the loss to minimize
    def loss(params):
        scale, offset = params
        snr_hist_corrected = scale * np.interp(snr_centers * scale - offset, snr_centers, snr_hist, left=0, right=0)
        return np.sum((snr_hist_corrected - gaussian_target)[mask]**2)
    
    # 4. Optimize the loss
    from scipy.optimize import minimize
    res = minimize(loss, x0=[1.0, 0.0], bounds=[(0.1, 10), (-3, 3)])
    scale_opt, offset_opt = res.x
    return scale_opt, offset_opt

def get_corrected_snr(
    snr_map: np.ndarray
) -> np.ndarray:
    """
    Correct the SNR map for correlated noise, using the `get_snr_correction` function.

    You should probably use the `get_snr_correction` anyway, as you will most certainly need
    the coefficients to correct the detection limits or flux measurmenets as well.
    """
    scale, offset = get_snr_correction(snr_map)
    snr_map_corrected = (snr_map + offset) / scale
    return snr_map_corrected



# ------------------------ #
# !-- Detection Limits --! #
# ------------------------ #

def flux2snr_factor(
    image_array2d: np.ndarray,
    psf_or_filter:np.ndarray|str,
    weights: np.ndarray | bool | None = True,
    input_is_noise_map: bool = False,
    scale: float = 1.0,
) -> np.ndarray:
    """
    Returns the conversion factor from flux to SNR.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image. From this image, the local noise is estimated by calculating the
        azimutal standard deviation profile.
    psf_or_filter : np.ndarray or str
        The PSF kernel used for the convolution in the SNR calculation. Will be automatically normalized to 1.
    weights : np.ndarray | None, optional
        2D array representing the weights used for the variance-weighted convolution in the SNR calculation.
        If None (or False), no variance-weighting will be applied (the weights will be ones). If True, the weights will be computed as
        the inverse of the local noise estimate (i.e., rp2d**(-2)). By default None.
    input_is_noise_map : bool, optional
        Wether the provided image_array2d is already a noise map. If True, the local noise estimation step will
        be skipped and the provided image will be used directly as noise map. This is useful if you want to provide
        a custom noise map, or avoid redundant computation. By default False.
    scale : float, optional
        Sometimes, the computed SNR map is biased by correlated noise (for instance the detector response or the image processing).
        In this case, the SNR map should be corrected by applying a scaling factor and an additive offset (see `get_snr_correction` for details).
        The resulting SNR map has a different SNR to flux conversion factor, which is corrected by this function.

    Returns
    -------
    np.ndarray
        The conversion factor from flux to SNR.

    Notes
    -----
    The signal estimator is defined as:
    ```
    S = convolve((W * I), PSF) = A (convolve(W, PSF**2)) if I = A PSF_shifted
    Var(S) = convolve((W^2 * Var(I)), PSF^2)
    A_1sigma = noise_map / (convolve(W, PSF**2))
    ```
    with `W` the weights used (should correspond to 1/Var(I) for optimal SNR), `I` the input image and
    `Var(I)` the square of the noise map. `A_1sigma` is the conversion factor from SNR to flux:
    ```
    SNR(injected_flux) = injected_flux / A_1sigma
    ```
    Here, A_1sigma is returned.

    This coefficient, alongside the SNR map, can be used to measure fluxes and uncertainties of detected sources
    from an SNR map. Indeed, the flux of a source can be measured as:
    ```
    flux = SNR * A_1sigma
    sigma_flux = 1 * A_1sigma # since SNR sim N(0,1)
    ```
    """
    # 1. Get kernel
    psf = _get_kernel(psf_or_filter)

    # 2. Get local noise estimate (necessary for defining PSF weighting)
    r, rp = get_radial_profile(image_array2d, aggregate_func=nanmedstd, bin_size = 3)
    r, rp2d = get_radial_profile_2D(r, rp, image_array2d) # rp2d is sigma
    
    if input_is_noise_map:
        noise_map = image_array2d
    else:
        noise_map = rp2d

    # 3. Get the weights for the variance-weighted convolution
    if weights is None or weights is False:
        variance_weights = np.ones_like(image_array2d)
    elif weights is True:
        variance_weights = noise_map**(-2)
    else:
        variance_weights = weights

    # 4. Generate the signal noise map from the pixel noise map
    noise_map = get_noise_map(
        noise_map,
        psf_or_filter=psf,
        weights=variance_weights,
        input_is_noise_map=True
    )
    convolved_weights = fftconvolve(variance_weights, psf**2, mode='same')
    A_1sigma = noise_map / convolved_weights

    # 5. Apply the SNR correction if needed
    A_1sigma_corrected = A_1sigma * scale
    return A_1sigma_corrected


def get_detlim_map(
    image_array2d: np.ndarray,
    psf_or_filter:np.ndarray|str,
    weights: np.ndarray | bool | None = True,
    input_is_noise_map: bool = False,
    n_sigmas:int|list|np.ndarray = 5,
    snr_map: np.ndarray = None,
    method:Literal["frequentist", "bayesian"] = "bayesian",
    scale: float = None,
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
    weights : np.ndarray | None, optional
        2D array representing the weights used for the variance-weighted convolution in the SNR calculation.
        If None (or False), no variance-weighting will be applied (the weights will be ones). If True, the weights will be computed as
        the inverse of the local noise estimate (i.e., rp2d**(-2)). By default None.
    input_is_noise_map : bool, optional
        Wether the provided image_array2d is already a noise map. If True, the local noise estimation step will
        be skipped and the provided image will be used directly as noise map. This is useful if you want to provide
        a custom noise map, or avoid redundant computation. By default False.
    n_sigmas : int | list, optional
        The number of sigmas for the detection limit. By default 5. If several values are provided, the output will be a
        three dimensional array.
    snr_map : np.ndarray, optional
        2D array representing the SNR map of the image. If provided, it will be used to compute upper limits on potential comapnions.
        If None, the SNR map will be computed from the image and the noise map. By default None.
    method : Literal["frequentist", "bayesian"], optional
        The method to use for confidence intervals. By default "bayesian" (avoids getting negative upper limits with a prior,
        which might happen with frequentist methods).
    scale : float, optional
        Sometimes, the computed SNR map is biased by correlated noise (for instance the detector response or the image processing).
        In this case, the SNR map should be corrected by applying a scaling factor and an additive offset (see `get_snr_correction` for details).
        The resulting SNR map has a different SNR to flux conversion factor, which changes the detection limit. This parameter allows to correct for this effect.
        If None, no correction will be applied. By default None. If provided, the snr_map should be provided as well, and should be the corrected SNR map
        (i.e., after applying the scale and offset).

    Returns
    -------
    np.ndarray
        2D array representing the noise map of the image.
    
    Notes
    -----
    The signal estimator is defined as:
    ```
    S = convolve((W * I), PSF) = A (convolve(W, PSF**2)) if I = A PSF_shifted
    Var(S) = convolve((W^2 * Var(I)), PSF^2)
    A_1sigma = noise_map / (convolve(W, PSF**2))
    ```
    with `W` the weights used (should correspond to 1/Var(I) for optimal SNR), `I` the input image and
    `Var(I)` the square of the noise map. `A_1sigma` is the conversion factor from SNR to flux:
    ```
    SNR(injected_flux) = injected_flux / A_1sigma
    ```
    """
    if scale is not None:
        assert snr_map is not None, "If scale is provided, the snr_map must be provided as well, and should be the corrected SNR map (i.e., after applying the scale and offset)."
    else:
        scale = 1

    n_sigmas_is_scalar = np.isscalar(n_sigmas)
    n_sigmas = np.array(n_sigmas)

    # 1. Get the conversion factor from flux to SNR
    A_1sigma = flux2snr_factor(
        image_array2d=image_array2d,
        psf_or_filter=psf_or_filter,
        weights=weights,
        input_is_noise_map=input_is_noise_map
    )

    # 2. Get the SNR map if not provided
    if snr_map is None:
        snr_map = get_snr(
            image_array2d=image_array2d,
            psf_or_filter=psf_or_filter,
            weights=weights
        )

    # 3. Frequentist method
    if method == "frequentist":
        out = A_1sigma * (n_sigmas.reshape(-1, 1, 1) + snr_map.reshape(1, *snr_map.shape))
    
    # 4. Bayesian method
    elif method == "bayesian":
        #alpha = norm.cdf(-n_sigmas).reshape(-1, 1, 1) # one-sided since upper limit
        alpha = norm.sf(n_sigmas).reshape(-1, 1, 1) # one-sided since upper limit
        out = A_1sigma * (
            snr_map.reshape(1, *snr_map.shape) + norm.isf(alpha * norm.cdf(snr_map.reshape(1, *snr_map.shape)))
        )

    else:
        raise ValueError(f"Unknown method: {method}. Must be 'frequentist' or 'bayesian'.")

    # 5. Apply the SNR correction if needed
    out = out * scale

    # 6. Return correct number of dimensions
    if n_sigmas_is_scalar:
        return out[0]
    else:
        return out
    
    
    
    
def get_detlim_curve(
    detlim_map: np.ndarray,
    detlim_Nsigma: int = 5,
    completeness: float = 0.95,
    pixel2arcsec: float = 0.11,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Converts a 2D detection limit map into a 1D detection limit curve at a given completeness
    (meaning that for a planet injected at a given radius and the detection limit, it will be above 
    the detection limit N_sigma used to compute the detlim_map in completeness fraction of the cases).

    Parameters
    ----------
    detlim_map : np.ndarray
        2D array representing the detection limit map of the image. This is the standard deviation of the signal estimator.
    detlim_Nsigma : int, optional
        The number of sigmas used to compute the detection limit map. By default 5.
    completeness : float, optional
        The completeness level for the detection limit curve. By default 0.95 (95% completeness).
    pixel2arcsec : float, optional
        Pixel scale (in arcseconds/pixel) to convert pixel radii to arcseconds (default is 0.11).
        Has no other purpose.
    
    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        radii and corresponding detection limit values.
    
    Notes
    -----
    In order to constrain the actual presence of a planet, you should use 2D maps and not 1D curves.
    If you really need 1D curves, take the azimutal max of the 2D map, where here we take an upscaled
    azimutal median (in order not to be biased by the presence of a source).

    With a completeness of 50%, you get the usual 5-sigma detection limit (to use for sensitivity evaluations
    only).
    """
    r, azimutal_median = get_radial_profile(
        detlim_map,
        aggregate_func=np.nanmedian,
        pixel2arcsec=pixel2arcsec
    )
    factor = (1 + norm.ppf(completeness) / detlim_Nsigma)
    return r, azimutal_median * factor


# -------------------- #
# !-- Aperture SNR --! #
# -------------------- #

# just for comparison

def get_aperture_kernel(
    image_array2d: np.ndarray,
    aperture_radius_pixels: float = 5.0
):
    """
    Returns a Heavyside kernel with the specified radius
    in pixels. This can then be passed to the `get_snr`
    functions for noise maps.
    """
    rgrid = RGrid.from_image(image_array2d).to_pixel()
    RR = rgrid.rr # in pixels
    kernel = (RR <= aperture_radius_pixels).astype(float)
    return kernel

def get_gaussian_kernel(
    image_array2d: np.ndarray,
    sigma_pixels: float = 5.0
):
    """
    Returns a Gaussian kernel with the specified standard
    deviation in pixels. This can then be passed to the
    `get_snr` func
    tions for noise maps.
    """
    rgrid = RGrid.from_image(image_array2d).to_pixel()
    RR = rgrid.rr # in pixels
    kernel = np.exp(-0.5 * (RR / sigma_pixels)**2)
    return kernel



