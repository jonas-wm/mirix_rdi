

import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import median_abs_deviation
from .psf_utils import get_psf, make_psf_even, make_psf_odd
from oakley import *
from .fft_utils import shift_image, find_star_position
from .rgrid import RGrid
from scipy.stats import norm, t as student_t
from typing import Literal


# ------------- #
# !-- Utils --! #
# ------------- #

# let's cache the generated PSF so that we don't have to re-generate it every time
kernel_psfs = {}

def _get_kernel(psf_or_filter) -> np.ndarray:
    """
    If a 2D PSF is provided (2D array), it will be returned normalized.
    """
    
    if isinstance(psf_or_filter, str):
        if psf_or_filter in kernel_psfs:
            return kernel_psfs[psf_or_filter]
        psf = get_psf(psf_or_filter, _remove_coronagraphic_mask=True, fov_pixels=255)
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

def nanmeanclip(q: float = 0.1) -> callable:
    """
    Returns a function that computes the mean of an array after clipping the lowest and highest q fraction of values.

    Parameters
    ----------
    q : float, optional
        Fraction of values to clip from both ends of the array. Must be between 0 and 0.5. Default is 0.1 (10%).
    """
    assert 0 <= q < 0.5, "q must be between 0 and 0.5"
    def _clipped_mean(arr):
        arr = arr[~np.isnan(arr)]  # remove NaNs
        if len(arr) == 0:
            return np.nan
        lower_bound = np.quantile(arr, q)
        upper_bound = np.quantile(arr, 1 - q)
        clipped_arr = arr[(arr >= lower_bound) & (arr <= upper_bound)]
        return np.mean(clipped_arr)

    return _clipped_mean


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
    nanmedstd_switch: int = 200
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
    nanmedstd_switch : int, optional
        Minimal number of pixels in the azimutal bin to use `nanmedstd` instead of `np.nanstd`. By default 400.
        Internally, the code uses `nanmedstd` to compute the local noise estimate instead of `np.nanstd`. However, if the number of pixels
        in the azimutal bin is very small, the uncertainty on `nanmedstd` is slightly different from the uncertainty on `np.nanstd`, and hence
        a SNR defined with `nanmedstd` will exhibit heavier tails, and thus the N_sigma detection limits would need to be upscaled. Hence, we
        have two options: use `nanmedstd` and upscale it, or use `np.nanstd` but be biased by the presence of astrophysical sources. The solution
        is to use `nanstd` at small separations (there is quite little chance of having a source there) and `nanmedstd` at large separations (the annulus
        is bigger, has more pixels, and thus the difference between `nanmedstd` and `nanstd` behavior is negligible).
    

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

    FYI for the nanmedstd switch, at 5 sigmas, 100 pixels in the annulus should lead to a 8% correction.
    And 200 pixels should lead to a 4% correction. This was measured with 1e8 draws from a normal distribution.
    200 pixels should correspond to about 1 arcsecond (because of the way i define bins).
    """
    if target_mask is None:
        target_mask = np.zeros_like(image_array2d, dtype=bool)
    
    # 1. Get kernel
    psf = _get_kernel(psf_or_filter)[::-1, ::-1]

    # 2. Count number of pixels in bins
    r, rp_count = get_radial_profile(np.where(target_mask | np.isnan(image_array2d), 0, 1), aggregate_func=np.sum, bin_size = 3, bin_subdivision=3)
    r = np.concatenate([r[:1], r[:-1]+0.11])
    
    # 3. Get local noise estimate
    r, rp_std = get_radial_profile(np.where(target_mask, np.nan, image_array2d), aggregate_func=np.nanstd, bin_size = 3, bin_subdivision=3)
    r, rp_medstd = get_radial_profile(np.where(target_mask, np.nan, image_array2d), aggregate_func=nanmedstd, bin_size = 3, bin_subdivision=3)
    rp = np.where(rp_count < nanmedstd_switch, rp_std, rp_medstd)  # use nanstd at low pixel counts, nanmedstd at high pixel counts
    _, rp2d = get_radial_profile_2D(r, rp, image_array2d) # rp2d is sigma
    
    # 4. Get the weights for the variance-weighted convolution
    if weights is None or weights is False:
        variance_weights = np.ones_like(image_array2d)
    elif weights is True:
        _, rp2d_medstd = get_radial_profile_2D(r, rp_medstd, image_array2d) # for weights (i don't care about statistics here, just weighting)
        variance_weights = rp2d_medstd**(-2)
    else:
        variance_weights = weights
        
    # 5. Generate noise map by convolving local noise with PSF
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
    psf = _get_kernel(psf_or_filter)[::-1, ::-1]

    # 2. Subtract azimutal mean
    r, mean_profile = get_radial_profile(
        np.where(target_mask, np.nan, image_array2d),
        aggregate_func=nanmeanclip(),  # or np.nanmedian for robustness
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
    weights: np.ndarray | bool | None = True,
    nanmedstd_switch: int = -1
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
    nanmedstd_switch : int, optional
        Minimal number of pixels in the azimutal bin to use `nanmedstd` instead of `np.nanstd`. By default 400.
        Internally, the code uses `nanmedstd` to compute the local noise estimate instead of `np.nanstd`. However, if the number of pixels
        in the azimutal bin is very small, the uncertainty on `nanmedstd` is slightly different from the uncertainty on `np.nanstd`, and hence
        a SNR defined with `nanmedstd` will exhibit heavier tails, and thus the N_sigma detection limits would need to be upscaled. Hence, we
        have two options: use `nanmedstd` and upscale it, or use `np.nanstd` but be biased by the presence of astrophysical sources. The solution
        is to use `nanstd` at small separations (there is quite little chance of having a source there) and `nanmedstd` at large separations (the annulus
        is bigger, has more pixels, and thus the difference between `nanmedstd` and `nanstd` behavior is negligible).
    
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
    noise_map = get_noise_map(image_array2d, psf_or_filter, target_mask, weights, nanmedstd_switch=nanmedstd_switch)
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


# ------------------------- #
# !-- Flux Measurements --! #
# ------------------------- #

def flux2snr_factor(
    image_array2d: np.ndarray,
    psf_or_filter:np.ndarray|str,
    weights: np.ndarray | bool | None = True,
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
    psf = _get_kernel(psf_or_filter)[::-1, ::-1]

    # 2. Get the weights for the variance-weighted convolution
    if weights is None or weights is False:
        variance_weights = np.ones_like(image_array2d)
    elif weights is True:
        r, rp = get_radial_profile(image_array2d, aggregate_func=nanmedstd, bin_size = 3)
        r, rp2d = get_radial_profile_2D(r, rp, image_array2d) # rp2d is sigma
            
        noise_map = rp2d
        variance_weights = noise_map**(-2)
    else:
        variance_weights = weights

    # 3. Generate the signal noise map from the pixel noise map
    noise_map = get_noise_map(
        image_array2d=image_array2d,
        psf_or_filter=psf,
        weights=variance_weights,
    )
    convolved_weights = fftconvolve(variance_weights, psf**2, mode='same')
    A_1sigma = noise_map / convolved_weights

    # 4. Apply the SNR correction if needed
    A_1sigma_corrected = A_1sigma * scale
    return A_1sigma_corrected




# ------------------------ #
# !-- Detection Limits --! #
# ------------------------ #

def get_detlim_map(
    image_array2d: np.ndarray,
    psf_or_filter:np.ndarray|str,
    weights: np.ndarray | bool | None = True,
    n_sigmas:int|list|np.ndarray = 5,
    snr_map: np.ndarray = None,
    method:Literal["frequentist", "bayesian"] = "bayesian",
    npix_per_element:int = -1,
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
    n_sigmas : int | list, optional
        The number of sigmas for the detection limit. By default 5. If several values are provided, the output will be a
        three dimensional array.
    snr_map : np.ndarray, optional
        2D array representing the SNR map of the image. If provided, it will be used to compute upper limits on potential comapnions.
        If None, the SNR map will be computed from the image and the noise map. By default None.
    method : Literal["frequentist", "bayesian"], optional
        The method to use for confidence intervals. By default "bayesian" (avoids getting negative upper limits with a prior,
        which might happen with frequentist methods).
    npix_per_element : int, optional
        Number of pixels per independent element. If you have N_pixels and N_pixels/2 independant elements (because your image
        is symmetric), then npix_per_element = 2. If you have N_pixels and N_pixels/10 independant elements (because you have
        convolved with a PSF of 10 pixels), then npix_per_element = 10. By default -1, which means do not include small sample statistics.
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
        scale = scale
    )

    # 2. Get the SNR map if not provided
    if snr_map is None:
        snr_map = get_snr(
            image_array2d=image_array2d,
            psf_or_filter=psf_or_filter,
            weights=weights
        )

    # 3. Prepare for the small sample statistics
    if npix_per_element > 0:
        alpha = norm.cdf(n_sigmas) # the quantile corresponding to gaussian N sigmas

        r, rp_count = get_radial_profile(np.where(np.isnan(snr_map), 0, 1), aggregate_func=np.sum, bin_size = 3, bin_subdivision=3)
        r = np.concatenate([r[:1], r[:-1]+0.11])
        _, rp_count2d = get_radial_profile_2D(r, rp_count, snr_map) # how many pixels the std has been computed on
        N_eff = rp_count2d / npix_per_element - 1  # number of independent elements in the annulus, minus 1 for the mean
        A_1sigma = A_1sigma * np.sqrt(N_eff / (N_eff - 1))  # small sample statistics correction for the mean uncertainty (see Mawet et al. 2014, Eq. 9)

        # 4. Frequentist method
        if method == "frequentist":
            out = A_1sigma * (
                snr_map.reshape(1, *snr_map.shape) + student_t.ppf(alpha.reshape(-1, 1, 1), df=N_eff.reshape(1, *N_eff.shape))
            )
        elif method == "bayesian":
            out = A_1sigma * (
                # something disappeared here, oups
            )
        else:
            pass

    else:
        # no small sample statistics, just use the gaussian quantile
        # 4. Frequentist method
        if method == "frequentist":
            out = A_1sigma * (n_sigmas.reshape(-1, 1, 1) + snr_map.reshape(1, *snr_map.shape))
        
        # 5. Bayesian method
        elif method == "bayesian":
            alpha = norm.sf(n_sigmas).reshape(-1, 1, 1) # one-sided since upper limit
            out = A_1sigma * (
                snr_map.reshape(1, *snr_map.shape) + norm.isf(alpha * norm.cdf(snr_map.reshape(1, *snr_map.shape)))
            )

        else:
            raise ValueError(f"Unknown method: {method}. Must be 'frequentist' or 'bayesian'.")

    # 7. Return correct number of dimensions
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
        2D array representing the detection limit map of the image.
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


def get_flux(
    image_array2d: np.ndarray,
    psf_or_filter:np.ndarray|str,
    weights: np.ndarray | bool | None = True,
    snr_map: np.ndarray = None,
    scale: float = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Measures the flux from residuals.
    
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
    snr_map : np.ndarray, optional
        If None, the SNR map will be computed from the image and the noise map. By default None.
    scale : float, optional
        Sometimes, the computed SNR map is biased by correlated noise (for instance the detector response or the image processing).
        In this case, the SNR map should be corrected by applying a scaling factor and an additive offset (see `get_snr_correction` for details).
        The resulting SNR map has a different SNR to flux conversion factor, which changes the detection limit. This parameter allows to correct for this effect.
        If None, no correction will be applied. By default None. If provided, the snr_map should be provided as well, and should be the corrected SNR map
        (i.e., after applying the scale and offset).
        This is only important for the scaling of the uncertainty on the outputted flux.

    Returns
    -------
    flux_map : np.ndarray
        2D array representing the flux map of the image.
    sigma_upper : np.ndarray
        2D array representing the upper uncertainty on the flux map of the image.
    sigma_lower : np.ndarray
        2D array representing the lower uncertainty on the flux map of the image. Negative.
    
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

    Internally, this function just call `get_detlim_map` for 0sigma, 1sigma and -1sigma
    ```
    """
    flux, flux_lower, flux_upper = get_detlim_map(
        image_array2d=image_array2d,
        psf_or_filter=psf_or_filter,
        weights=weights,
        n_sigmas=[0, -1, 1],
        snr_map=snr_map,
        method="bayesian",
        scale=scale
    )
    # whenever nan, set to lowest value in the map
    flux[np.isnan(flux)] = np.nanmin(flux)
    flux_lower[np.isnan(flux_lower)] = np.nanmin(flux_lower)
    flux_upper[np.isnan(flux_upper)] = np.nanmin(flux_upper)

    return flux, flux_upper - flux, flux_lower - flux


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



# ------------------ #
# !-- Morphology --! #
# ------------------ #

def get_morphology(
    image_array2d: np.ndarray,
    psf_kernel,
    alt_kernel,
    weights: np.ndarray | bool | None = True
):
    """
    Returns a SNR-like metric (following N(0,1) under the null hypothesis that there is either no source 
    or a PSF shaped source). This helps ruling out bad pixels or evtended sources.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image. From this image, the local noise is estimated by calculating the azimutal standard deviation profile.
    psf_kernel : np.ndarray
        2D array representing the PSF kernel. Will be automatically normalized to 1.
    alt_kernel : np.ndarray
        2D array representing the object for which we aim to detect the morphology.
    weights : np.ndarray | bool | None, optional
        Passed to `get_snr`.

    Returns
    -------
    np.ndarray
        2D array representing the morphology metric map of the image. High deviations from zero indicate
        that the source is not PSF-shaped.
    """
    # 1. Get the SNR map with the PSF kernel
    snr_map_psf = get_snr(
        image_array2d=image_array2d,
        psf_or_filter=psf_kernel,
        weights=weights
    )

    # 2. Get the SNR map with the alternative kernel
    snr_map_alt = get_snr(
        image_array2d=image_array2d,
        psf_or_filter=alt_kernel,
        weights=weights
    )

    # 3. Compute the beta ratio
    beta = np.sqrt(np.sum(psf_kernel**2)) * np.sqrt(np.sum(alt_kernel**2)) / np.sum(psf_kernel * alt_kernel)
    
    # 4. Define the morphology metric
    morphology_map = (snr_map_psf - beta * snr_map_alt) / np.sqrt(np.maximum(beta**2 - 1, 1e-16))
    morphology_map = get_corrected_snr(morphology_map) # scales up or down in case of correlated noise, and recenters the distribution around 0
    return morphology_map

def get_badpix_morphology(
    image_array2d: np.ndarray,
    psf_or_filter:np.ndarray|str
):
    """
    Checks for bad pixels who might generate a PSF signature.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array, residuals.
    psf_or_filter : np.ndarray or str
        Either a 2D array representing the PSF kernel or a string representing the filter name.
    weights : np.ndarray | bool | None, optional
        Passed to `get_snr`.

    Returns
    -------
    np.ndarray
        2D array representing the morphology metric map of the image. High deviations from zero indicate
        that the source is not PSF-shaped, and might be a bad pixel.
    """
    weights = True
    # 1. Get the PSF kernel
    psf_kernel = _get_kernel(psf_or_filter)

    # 2. Get the alternative kernel
    import copy
    alt_kernel = copy.deepcopy(psf_kernel)
    central_pixel_coords = np.array(alt_kernel.shape) // 2 # alt_kernel is expected to be of uneven shape
    # remove the central pixel
    alt_kernel[central_pixel_coords[0], central_pixel_coords[1]] = 0
    alt_kernel /= np.sum(alt_kernel) # renormalize

    return get_morphology(image_array2d, psf_kernel, alt_kernel, weights=weights)



# -------------------- #
# !-- Transmission --! #
# -------------------- #

def get_alignment_transmission_map(
    companion_psf:np.ndarray,
    stellar_psf:np.ndarray = None,
    kernel:np.ndarray|str = None
    #weights: np.ndarray | bool | None = True,
) -> np.ndarray:
    """
    Returns the throughput of the alignment step during RDI (necessary whenever you align
    a star to the target in the pipeline, as the presence of a companion might bias the alignment).

    Parameters
    ----------
    companion_psf : np.ndarray
        The expected PSF of the companion, centered at the center of the image (not on the companion).
        The shape of the PSF defines the shape of the output transmission map.
    stellar_psf : np.ndarray, optional
        If you expect the stellar PSF to be different from the companion PSF (e.g. if there is a coronagraphic mask
        or if you expect some brighter fatter effect). SHould have the same shape as the companion PSF.
        I would not pass the true image, a synthetic PSF would be better, as we rely on the spatial derivaztive of this
        image, and the presence of noise might make things messy.
    kernel:np.ndarray
        The kernel used for the flux measurement (or SNR estimation). If None, the companion psf
        will be used.

    Returns
    -------
    np.ndarray
        Algorithmic throughput. Divide by this to correct for oversubtraction of the companion PSF during the
        alignment step.

    Notes
    -----
    No particular scaling is needed for the input PSFs and kernel. The transmission map will be automatically
    scaled to equal to one at the largest separations.

    Because of the mathematical derivation of the transmission map, internally the PSFs and kernels need to
    have odd shapes. The actual required transmission map might however need to be of even shape. Thus, all input
    arrays will be converted to odd shapes by padding with a row and a column and shifting y half a pixel in 
    each direction. THe resulting transmission map will be or odd shape as well, and we will shift it in the opposite
    direction by half a pixel again and crop it to the original shape of the PSF.
    """
    if stellar_psf is None:
        stellar_psf = companion_psf
    assert companion_psf.shape == stellar_psf.shape, "Companion PSF and stellar PSF must have the same shape."

    # 1. Get the kernel
    if isinstance(kernel, str):
        kernel = _get_kernel(kernel)
    elif kernel is None:
        kernel = companion_psf

    # 2. Convert shapes
    def _to_odd_shape(array):
        dx, dy = 0, 0
        if array.shape[0] % 2 == 0:
            array = np.pad(array, ((1, 0), (0, 0)), mode='constant')
            dy = -0.5
        if array.shape[1] % 2 == 0:
            array = np.pad(array, ((0, 0), (1, 0)), mode='constant')
            dx = -0.5
        if dx != 0 or dy != 0:
            array = shift_image(array, dx=dx, dy=dy)
        return array

    def _to_even_shape(array):
        dx, dy = 0, 0
        if array.shape[0] % 2 == 1:
            array = array[1:, :]
            dy = 0.5
        if array.shape[1] % 2 == 1:
            array = array[:, 1:]
            dx = 0.5
        if dx != 0 or dy != 0:
            array = shift_image(array, dx=dx, dy=dy)
        return array

    companion_psf = _to_odd_shape(companion_psf)
    stellar_psf = _to_odd_shape(stellar_psf)
    kernel = _to_odd_shape(kernel)

    # 3. Compute autocorrelations:
    A = fftconvolve(stellar_psf, stellar_psf[::-1, ::-1], mode='same')
    B = fftconvolve(companion_psf, stellar_psf[::-1, ::-1], mode='same')
    

    # 4. Compute their derivatives
    dx = dy = 0.01 # for finite difference, in pixels
    #dA_dx = (shift_image(A, dy=0, dx=dx) - shift_image(A, dy=0, dx=-dx)) / (2 * dx) # shape (ny, nx) 
    #dA_dy = (shift_image(A, dy=dy, dx=0) - shift_image(A, dy=-dy, dx=0)) / (2 * dy) # shape (ny, nx)
    dB_dx = (shift_image(B, dy=0, dx=dx) - shift_image(B, dy=0, dx=-dx)) / (2 * dx) # shape (ny, nx)
    dB_dy = (shift_image(B, dy=dy, dx=0) - shift_image(B, dy=-dy, dx=0)) / (2 * dy) # shape (ny, nx)
    A0 = A[A.shape[0]//2, A.shape[1]//2] # shape () # valid since odd shape, this is indeed the middle pixel

    # 5. Compute the Inverse Hessian of A
    d2A_dx2 = (shift_image(A, dy=0, dx=dx) - 2 * A + shift_image(A, dy=0, dx=-dx)) / (dx**2)
    d2A_dy2 = (shift_image(A, dy=dy, dx=0) - 2 * A + shift_image(A, dy=-dy, dx=0)) / (dy**2)
    d2A_dxdy = (shift_image(A, dy=dy, dx=dx) - shift_image(A, dy=dy, dx=-dx) - shift_image(A, dy=-dy, dx=dx) + shift_image(A, dy=-dy, dx=-dx)) / (4 * dx * dy)
    
    Ha = np.array([[d2A_dx2, d2A_dxdy], [d2A_dxdy, d2A_dy2]]) # shape (2, 2, ny, nx)
    Ha0 = Ha[:, :, Ha.shape[2]//2, Ha.shape[3]//2] # shape (2, 2) # valid since odd shape, this is indeed the middle pixel
    Ha0_inv = np.linalg.inv(Ha0) # shape (2, 2)

    # 6. Compute stellar PSF derivative
    dPs_dx = (shift_image(stellar_psf, dy=0, dx=dx) - shift_image(stellar_psf, dy=0, dx=-dx)) / (2 * dx) # shape (ny, nx)
    dPs_dy = (shift_image(stellar_psf, dy=dy, dx=0) - shift_image(stellar_psf, dy=-dy, dx=0)) / (2 * dy) # shape (ny, nx)
    # gradPs = np.stack([dPs_dx, dPs_dy], axis=0) # shape (2, ny, nx)

    # 7. Compute correlations with kernel
    PcKernel = np.sum(companion_psf * kernel) # shape ()
    PsKernel = fftconvolve(stellar_psf, kernel[::-1, ::-1], mode='same')

    # 8. Compute the transmission map
    Tr_map1 = PcKernel # shape ()
    Tr_map3 = B / A0 * PsKernel # shape (ny, nx)
    gradB = np.stack([dB_dx, dB_dy], axis=0) # shape (2, ny, nx)
    Ha0_inv_gradB = np.linalg.matmul(Ha0_inv, gradB.reshape(2, -1)).reshape(2, *gradB.shape[1:]) # shape (2, ny, nx)
    #Ha0_inv_gradB_dot_gradPs = np.sum(Ha0_inv_gradB * gradPs, axis=0) # shape (ny, nx)
    #Tr_map2 = fftconvolve(Ha0_inv_gradB_dot_gradPs, kernel[::-1, ::-1], mode='same') # shape (ny, nx)
    dPs_dx_kernel = fftconvolve(dPs_dx, kernel[::-1, ::-1], mode='same') # shape (ny, nx)
    dPs_dy_kernel = fftconvolve(dPs_dy, kernel[::-1, ::-1], mode='same') # shape (ny, nx)
    gradPsKernel = np.stack([dPs_dx_kernel, dPs_dy_kernel], axis=0) # shape (2, ny, nx)
    Tr_map2 = np.sum(Ha0_inv_gradB * gradPsKernel, axis=0) # shape (ny, nx)

    Tr_map = Tr_map1 + Tr_map2 - Tr_map3

    # 9. Normalize
    #Tr_map /= np.nanmax(Tr_map)
    Tr_map /= Tr_map1

    # 10. Convert back to even shape
    Tr_map = _to_even_shape(Tr_map)

    return Tr_map


# ------------------------ #
# !-- SNR Transmission --! #
# ------------------------ #

def get_meanval_transmission_map(
    companion_psf: np.ndarray,
    kernel: np.ndarray | str = None,
    symmetric: bool = False
) -> np.ndarray:
    """
    At very small separations, the companion PSF might bias the estimation
    of the local mean value. Indeed, the `snr` computation subtracts an azimutal
    median from the image, in order to make sure that it is centered around zero.
    However, if a companion is present, the azimutal median will be biased towards
    the companion flux, which might lead to an oversubtraction. This is what the
    current function takes into account.

    Parameters
    ----------
    companion_psf : np.ndarray
        The expected PSF of the companion, centered at the center of the image (not on the companion).
        The shape of the PSF defines the shape of the output transmission map.
    kernel : np.ndarray or str, optional
        The kernel used for the flux measurement (or SNR estimation). If None, the companion psf
        will be used. By default None.
    symmetric : bool, optional
        If True, the companion will be injcted on both sides of the image. This might be necessary
        if a symmetrization step was included in the pipeline to mitigate residual speckle noise. By default False.

    Returns
    -------
    np.ndarray
        Algorithmic throughput. Divide by this to correct for oversubtraction of the companion PSF during the
        azimutal median subtraction step.
    """
    max_companion_shape = np.max(companion_psf.shape)
    shift_extent = max_companion_shape // 2 + 1
    shifts = np.arange(0, shift_extent) + 0.5
    throughput_map = []
    for shift in ProgressBar(shifts):
        if kernel is None:
            kernel = companion_psf
        # 1. Shift the PSF to some location
        if not symmetric:
            shifted_psf = shift_image(companion_psf, dx=shift, dy=0)
            shifted_kernel = shift_image(kernel, dx=shift, dy=0)
        else:
            shifted_psf = shift_image(companion_psf, dx=shift, dy=0) + shift_image(companion_psf, dx=-shift, dy=0)
            shifted_kernel = shift_image(kernel, dx=shift, dy=0) + shift_image(kernel, dx=-shift, dy=0)

        # 2. Compute the azimutal mean
        r, azimutal_mean = get_radial_profile(
            shifted_psf,
            aggregate_func=nanmeanclip()
        )
        _, meanmap = get_radial_profile_2D(r, azimutal_mean, shifted_psf)
        shifted_psf_mediansub = shifted_psf - meanmap
        throughput = np.sum(shifted_psf_mediansub * shifted_kernel / 2) / np.sum(companion_psf * kernel)
        throughput_map.append(throughput)
    throughput_map = np.array(throughput_map)
    _, throughput_map_2d = get_radial_profile_2D(shifts, throughput_map, companion_psf, pixel2arcsec=1.0)
    throughput_map_2d = np.clip(throughput_map_2d, 0, 1) # because of behavior at the edges of the image
    return throughput_map_2d
        

# def get_std_transmission_map(
#     image_array2d: np.ndarray,
#     psf_or_filter: np.ndarray|str,
#     n_sigmas: int = 5,
#     symmetric = True,
# ) -> np.ndarray:
#     """
#     The presence of a PSF will increase the azimutal standard deviation, and hence
#     the noise map, leading to a lwoer SNR and an effective attenuation of the companion flux,
#     which needs to be corrected for. This function returns the effective attenuation
#     related to this effect.

#     Parameters
#     ----------
#     image_array2d : np.ndarray
#         2D array representing the image. From this image, the number of pixels
#         per annulus is computed.
#     psf_or_filter : np.ndarray or str
#         The PSF kernel used for the convolution in the SNR calculation. Used for predicting
#         PSF dilution and PSF std contribution in annulus.
#         Providing filter name is better.
#     n_sigmas : int, optional
#         The number of sigmas for the detection limit. By default 5.

#     Returns
#     -------
#     np.ndarray
#         2D array representing the effective attenuation of the companion flux due to the presence of a
#         PSF in the image, which increases the azimutal standard deviation and hence the noise map.

#     Notes
#     -----
#     This function can start to diverge at very small separations, and this is completly expected.
#     THe impact of the presence of a PSF on azimutal noise explodes faster (x^2 instead of x)
#     than the signal.
#     """

#     # 1. Compute the number of pixels in each annulus
#     r, rp_count = get_radial_profile(np.where(np.isnan(image_array2d), 0, 1), aggregate_func=np.sum, bin_size = 3, bin_subdivision=3)
#     _, rp2d = get_radial_profile_2D(r, rp_count, image_array2d)

#     # 2. Find how much flux of the PSF falls in the annulus located at radius r
#     companion_psf = _get_kernel(psf_or_filter)
#     companion_inmask_squared = []
#     for _r in r:
#         mask_3pix = RGrid.from_image(companion_psf).to_pixel().mask(r_min=_r-1.5, r_max=_r+1.5, x_offset=-_r) # shift the mask instead of the PSF, faster
#         if not symmetric:
#             companion_inmask_squared.append(np.sum(companion_psf[mask_3pix]**2))
#         else:
#             companion_inmask_squared.append(np.sum(companion_psf[mask_3pix]**2) * 2)
#     companion_inmask_squared = np.array(companion_inmask_squared)
#     _, companion_inmask_squared = get_radial_profile_2D(r, companion_inmask_squared, image_array2d)
  
#     dilution_factor_squared = np.sum(companion_psf**2)

#     return np.sqrt(
#         1 - (n_sigmas**2 / rp2d) * (companion_inmask_squared / dilution_factor_squared)
#     )



def get_std_transmission_map(
    image_array2d: np.ndarray,
    psf_or_filter: np.ndarray|str,
    n_sigmas: int = 5,
    symmetric = True,
) -> np.ndarray:
    """
    The presence of a PSF will increase the azimutal standard deviation, and hence
    the noise map, leading to a lwoer SNR and an effective attenuation of the companion flux,
    which needs to be corrected for. This function returns the effective attenuation
    related to this effect.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image. From this image, the number of pixels
        per annulus is computed.
    psf_or_filter : np.ndarray or str
        The PSF kernel used for the convolution in the SNR calculation. Used for predicting
        PSF dilution and PSF std contribution in annulus.
        Providing filter name is better.
    n_sigmas : int, optional
        The number of sigmas for the detection limit. By default 5.

    Returns
    -------
    np.ndarray
        2D array representing the effective attenuation of the companion flux due to the presence of a
        PSF in the image, which increases the azimutal standard deviation and hence the noise map.

    Notes
    -----
    This function can start to diverge at very small separations, and this is completly expected.
    THe impact of the presence of a PSF on azimutal noise explodes faster (x^2 instead of x)
    than the signal.
    """

    # 1. Compute the number of pixels in each annulus
    r, rp_count = get_radial_profile(np.where(np.isnan(image_array2d), 0, 1), aggregate_func=np.sum, bin_size = 3, bin_subdivision=3, pixel2arcsec=1)
    # _, rp2d = get_radial_profile_2D(r, rp_count, image_array2d, pixel2arcsec=1)

    # 2. Find how much flux of the PSF falls in the annulus located at radius r
    companion_psf = _get_kernel(psf_or_filter)
    companion_inmask_var = []
    for _r in r:
        mask_3pix = RGrid.from_image(companion_psf).to_pixel().mask(
            r_min=_r-0.5, r_max=_r+0.5, x_offset=-_r,
            x_min=0 if symmetric else None
        ) # shift the mask instead of the PSF, faster
        companion_inmask_var.append(np.var(companion_psf[mask_3pix]))
        
    companion_inmask_var = np.array(companion_inmask_var)
    _, companion_inmask_var = get_radial_profile_2D(r, companion_inmask_var, image_array2d, pixel2arcsec=1)
  
    dilution_factor_squared = np.sum(companion_psf**2)

    return np.sqrt(
        1 - (n_sigmas**2) * (companion_inmask_var / dilution_factor_squared)
    )


    
    



# ------------------------------- #
# !-- Small Sample Statistics --! #
# ------------------------------- #

def _get_small_sample_correction(N_eff: int, N_sigmas: int = 5) -> float:
    """
    Returns the small sample correction factor for a given number of effective samples and a given number of sigmas.

    Parameters
    ----------
    N_eff : int
        The effective number of independent samples. e.g. the number of pixels in an annulus (prior to convolution),
        or the number of FWHM-sized apertures in an annulus (after convolution).
    N_sigmas : int, optional
        The number of sigmas for the detection limit. By default 5.
    
    Returns
    -------
    float
        The small sample correction factor to apply to the detection limit. Multiply the N_sigma detection limit by
        this factor to get the corrected detection limit.
    
    Notes
    -----
    The small sample correction factor is computed using the formula from Mawet et al. (2014).
    """
    # 1. Compute the equivalent false positive rate for a Gaussian distribution
    fpr = norm.sf(N_sigmas)  # one-sided since upper limit

    # 2. Find the number of stds for a Student's t-distribution with N_eff-1 degrees of freedom
    t_value = student_t.isf(fpr, df=N_eff - 1)  # one-sided since upper limit

    # 3. Additional factor that i don't remember where is comes from
    additional_factor = np.sqrt(1 + 1 / N_eff)

    return t_value * additional_factor / N_sigmas

def get_small_sample_correction_map(image_array2d: np.ndarray, N_sigmas: int = 5, npix_per_element: int = 1) -> np.ndarray:
    """
    Counts how many pixels were used to compute the noise map. Returns the ratio between the
    5 sigma limit assuming gaussian distribution and the 5 sigma limit assuming Student's
    t-distribution with N_eff-1 degrees of freedom. In other words, 
    `treshold = N_sigmas*get_small_sample_correction_map()` returns the treshold to claim
    a detection. And `detection_limit_true = detection_limit_gaussian_nsigma*get_small_sample_correction_map()`
    returns the true detection limit.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image. On this image, the annuli are defined, and the number of pixels in each annulus is counted.
    N_sigmas : int, optional
        The detection treshold in SNR units. By default 5.
        Corresponds to a false positive rate of `norm.sf(N_sigmas) = 1 - norm.cdf(N_sigmas)` (one-sided).
    npix_per_element : int, optional
        The number of pixels per independent element. For instance, if the image is convolved with a PSF, the number of pixels per independent
        element is the number of pixels in the PSF.

    Returns
    -------
    np.ndarray
        2D array representing the small sample correction factor for each pixel in the image. This factor should be multiplied
        to the detection limit map to get the true detection limit, and should divide the SNR map to get the true SNR map.
    """
    r, rp_count = get_radial_profile(np.where(np.isnan(image_array2d), 0, 1), aggregate_func=np.sum, bin_size = 3, bin_subdivision=3)
    _, rp2d = get_radial_profile_2D(r, rp_count, image_array2d)
    N_eff = rp2d / npix_per_element
    small_sample_correction = _get_small_sample_correction(N_eff, N_sigmas=N_sigmas)
    return small_sample_correction
