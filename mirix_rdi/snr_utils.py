



import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import median_abs_deviation
from .psf_utils import get_psf, make_psf_even, make_psf_odd
from oakley import *
from .fft_utils import shift_image, crop_to, pad_to
from .rgrid import RGrid
from scipy.stats import norm, t as student_t
from typing import Literal
from scipy.interpolate import interp1d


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
        psf /= np.sum(psf)  # normalize to 1, but this isn't actually necessary
        kernel_psfs[psf_or_filter] = psf
    else:
        psf = psf_or_filter
        psf = psf / np.sum(psf)
    return psf


# ============= #
def nanmedstd(arr: np.ndarray, axis=None) -> np.ndarray:
    """
    Returns an estimate of the standard deviation robust to outliers.
    """
    return median_abs_deviation(
        arr, axis=axis, nan_policy='omit', scale='normal'
    )


# =========== #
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


# ============= #
def get_radial_masks(
    image_array2d: np.ndarray,
    bin_size: float = 1,
    bin_subdivision: int = 1,
    stop_at_edge: bool = True
) -> list[np.ndarray]:
    """
    Creates a disjoint set of radial bins for a 2D image, in arcseconds.
    
    Parameters
    ----------
    image_array2d : np.ndarray
        2D array of the image. Unused here but used to get the shape of the image.
    bin_size : float, optional
        Size of the radial bins in pixels. Default is 1 pixel.
    bin_subdivision : int, optional
        If this number is greater than 1, bins will overlap. For instance, if bin_size=2
        and bin_subdivision=2, the bins will be [0, 2], [1, 3], [2, 4], etc. Default is 1 (no overlap).
        Having no overlap is required for the SNR computations, because otherwise regions in the masks
        become correlated as they share pixels.
    stop_at_edge : bool, optional
        The masks need to fully cover the image. But if you use radial bins all the way,
        in the corners of the image, you will have very small radial bins. The idea
        is thus, if stop_at_edge is True, to stop the radial bins at the edge of the image
        (i.e. the maximum radius that is fully contained in the image) and return
        a last mask that is everything that is missing (hence, the corners of the image).
    
    Returns
    -------
    list[np.ndarray]
        List of masks.
    """
    # 1. Get the grid in pixels
    rgrid = RGrid.from_image(image_array2d).to_pixel()

    # 2. Define radial bins
    max_radius = np.max([np.abs(rgrid.xx).max(), np.abs(rgrid.yy).max()]) if stop_at_edge else np.max(rgrid.rr)
    r_bins_left = np.arange(0, max_radius-bin_size, bin_size/bin_subdivision)
    r_bins_right = r_bins_left + bin_size
    r_bins_right[-1] = np.inf # make sure that the masks cover the full image

    # 3. Create masks for each bin
    masks = []
    for r_left, r_right in zip(r_bins_left, r_bins_right):
        mask = (rgrid.rr >= r_left) & (rgrid.rr < r_right)
        masks.append(mask)
    return masks


# ============= #
def get_radial_profile(
    image_array2d: np.ndarray,
    aggregate_func: callable = nanmedstd,
    pixel2arcsec: float = 0.11,
    bins: list[np.ndarray]|tuple[float, int] = (1, 1),
    bin_center_func: callable = np.median
):
    """
    Compute the radial profile of a 2D image by aggregating pixel values
    in radial bins.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array of the image.
    aggregate_func : callable, optional
        Function to aggregate pixel values at each radius (default is `nanmedstd`).
        Must take a 1D array as input and return a single value. Must be an
        intensive function (i.e. mean, median, std, etc.) and not an extensive function (i.e. sum),
        otherwise the number of pixels in each bin (which isn't constant) will appear in the result.
    pixel2arcsec : float, optional
        Pixel scale (in arcseconds/pixel), by default 0.11.
    bins : list[np.ndarray] or tuple[float, int], optional
        If a list of masks is provided, those will be used to define the radial bins.
        If a tuple is provided, it should contain (bin_size, bin_subdivision). See `get_radial_masks`
        for more information on how the bins are defined. By default, (1, 1) is used.
    bin_center_func : callable, optional
        Function to compute the representative radius of each bin (default is `np.median`). Must take a 1D
        array as input and return a single value.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        1D array of radial distances (in arcseconds if pixel2arcsec is not 1, else in pixels)
        and 1D array of aggregated values corresponding to each radial bin.
        Radial distances are defined as the mean radius of each bin.

    Notes
    -----
    The star is assumed to be at the center of the image.
    """
    # 1. Get the radial bins
    if isinstance(bins, tuple):
        bin_size, bin_subdivision = bins
        masks = get_radial_masks(image_array2d, bin_size=bin_size, bin_subdivision=bin_subdivision)
    else:
        assert isinstance(bins, list) and all(isinstance(mask, np.ndarray) for mask in bins), "bins must be a list of masks or a tuple (bin_size, bin_subdivision)"
        masks = bins
    # Remove empty masks
    masks = [mask for mask in masks if np.any(mask)]
    assert len(masks) > 0, "No valid radial bins found. Check the binning parameters and the image size."

    # 2. Compute the radial profile
    rr = RGrid.from_image(image_array2d).to_pixel().rr
    r_arcsec = np.array([bin_center_func(rr[mask]) * pixel2arcsec for mask in masks])
    # r_arcsec[0] = 0.0  # ensure the first bin is at 0
    profile_1d = np.array([aggregate_func(image_array2d[mask]) for mask in masks])
    return r_arcsec, profile_1d


# ============= #
def get_radial_profile_2D(
        r_arcsec:np.ndarray,
        profile_1d:np.ndarray,
        image_array2d:np.ndarray,
        pixel2arcsec:float = 0.11,
        interpolation: Literal['linear', 'nearest', 'quadratic', 'cubic'] = 'linear',
    ) -> tuple[np.ndarray, np.ndarray]:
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
    interpolation : str, optional
        Interpolation method to use when creating the 2D profile. Options are 'linear', 'nearest', 'quadratic', 'cubic'. Default is 'linear'.
        Used to project 1D curve onto 2D space.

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
    valid_pixels = ~(np.isnan(profile_1d)|(np.isnan(r_arcsec)))
    r_valid_pixels = r_arcsec[valid_pixels]
    p_valid_pixels = profile_1d[valid_pixels]

    ifunc = interp1d(
        r_valid_pixels,
        p_valid_pixels,
        kind=interpolation,
        bounds_error=False,
        fill_value="extrapolate"
    )
    profile_2d = ifunc(RR)
    # replace values outside of range by constant values
    profile_2d[RR > r_valid_pixels.max()] = np.nanmedian(p_valid_pixels)

    # 3. Create the coordinates array
    coords_2d = np.stack((XX, YY), axis=-1)  # shape (ny, nx, 2)
    return coords_2d, profile_2d


# ============= #
def get_stdperpix_map(
    image_array2d: np.ndarray,
    radial_masks: list[np.ndarray],
    target_mask: np.ndarray|None = None,
    nanmedstd_switch: int = 200,
    interpolation: None|Literal["linear", "nearest", "zero", "slinear", "quadratic", "cubic"] = None,
    bin_center_func: callable = np.median
) -> np.ndarray:
    """
    Estimates for each pixel the noise per pixel. 

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array of the image. Noise will be estimated from the azimutal std in radial bins.
    radial_masks : list[np.ndarray]
        List of masks defining the radial bins. 
    target_mask : np.ndarray, optional
        When you compute an SNR map and you have an actual detection, the noise map will be overestimated
        (because pixels are polluted by actual signal). To avoid this, you can provide a mask of the target
        (1 where the target is, 0 elsewhere) and the noise will be estimated with those pixels masked out.
    nanmedstd_switch : int, optional
        Minimal number of pixels in the azimutal bin to use `nanmedstd` instead of `np.nanstd`. By default 200.
        Internally, the code uses `nanmedstd` to compute the local noise estimate instead of `np.nanstd`. However, if the number of pixels
        in the azimutal bin is very small, the uncertainty on `nanmedstd` is slightly different from the uncertainty on `np.nanstd`, and hence
        a SNR defined with `nanmedstd` will exhibit heavier tails, and thus the N_sigma detection limits would need to be upscaled. Hence, we
        have two options: use `nanmedstd` and upscale it, or use `np.nanstd` but be biased by the presence of astrophysical sources. The solution
        is to use `nanstd` at small separations (there is quite little chance of having a source there) and `nanmedstd` at large separations (the annulus
        is bigger, has more pixels, and thus the difference between `nanmedstd` and `nanstd` behavior is negligible).
    interpolation : str, optional
        How to project the std computed per mask onto the full image. Computes one
        std and radius per mask, then interpolates the std to all pixels depending on
        their radius. If None, uses the masks instead and sets the std of each pixel to
        be the std of the mask it belongs to.
    bin_center_func : callable, optional
        Decides how to compute the representative radius for each bin. Default is np.median, but a more conservative choice
        would be np.max. Takes a 1D array of the radii of the pixels in the bin and returns a single value.
    
    Returns
    -------
    np.ndarray
        2D array of the noise per pixel, same shape as `image_array2d`.
    """
    if target_mask is None:
        target_mask = np.zeros_like(image_array2d, dtype=bool)

    if interpolation is None:
        std_perpix_profile = np.zeros_like(radial_masks[0], dtype=float)
        for mask in radial_masks:
            no_target_mask = ~target_mask & mask
            if np.sum(no_target_mask) < nanmedstd_switch:
                std_perpix_profile[mask] = np.nanstd(image_array2d[no_target_mask], ddof=1)
            else:
                std_perpix_profile[mask] = nanmedstd(image_array2d[no_target_mask])
        return std_perpix_profile


    # 1. Count the number of pixels in each bin
    r, count_profile = get_radial_profile(
        np.where(target_mask | np.isnan(image_array2d), 0, 1),
        aggregate_func=np.sum,
        pixel2arcsec=1,
        bins = radial_masks,
        bin_center_func = bin_center_func
    )

    # 2. Compute the noise profile
    r, std_profile = get_radial_profile(
        np.where(target_mask, np.nan, image_array2d),
        aggregate_func=lambda x: np.nanstd(x, ddof=1),
        bins = radial_masks,
        bin_center_func = bin_center_func,
        pixel2arcsec=1
    )
    r, medstd_profile = get_radial_profile(
        np.where(target_mask, np.nan, image_array2d),
        aggregate_func=nanmedstd,
        bins = radial_masks,
        bin_center_func = bin_center_func,
        pixel2arcsec=1
    )

    # 3. Choose the std profile based on the number of pixels in each bin
    std_perpix_profile = np.where(count_profile < nanmedstd_switch, std_profile, medstd_profile)
    _, std_perpix_map = get_radial_profile_2D(r, std_perpix_profile, image_array2d, interpolation=interpolation, pixel2arcsec=1)

    return std_perpix_map




# -------------------- #
# !-- Signal2Noise --! #
# -------------------- #


# ==================== #
def get_snr(
    signal_map: np.ndarray,
    noise_map: np.ndarray
):
    """
    Parameters
    ----------
    signal_map : np.ndarray
        2D array of the signal map. Computed from `get_signal_map`.
    noise_map : np.ndarray
        2D array of the noise map. Computed from `get_noise_map`.

    Returns
    -------
    np.ndarray
        `signal_map / noise_map`.
    """
    return signal_map / noise_map


# ==================== #
def get_snr_correction(
    snr_map: np.ndarray
) -> tuple[float, float]:
    """
    The computation of the SNR map is biased by the fact that the noise
    is correlated between adjacent pixels, due to detector effects or
    the processing of the image (e.g. interpolation after shifts).

    This function corrects the SNR map by fitting for a scaling factor
    and an additive offset so that the SNR distribution is as close as
    possible to a gaussian between -3 and 3 sigmas.

    Returns
    -------
    tuple[float, float]
        The scaling factor and the additive offset to apply to the SNR map.

    Notes
    -----
    Here is how the correction should be applied to the SNR map:
    ```python
    scale, offset = get_snr_correction(snr_map)
    snr_map_corrected = (snr_map - offset) / scale
    ```

    Alternatively, you can directly use `get_corrected_snr` which does this for you.
    ```python
    snr_map_corrected = get_corrected_snr(snr_map)
    ```

    However, you might need to keep the scale value, as you now need it to convert
    SNR to flux, which you will need for detection limits.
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
        snr_hist_corrected = scale * np.interp(snr_centers * scale + offset, snr_centers, snr_hist, left=0, right=0)
        return np.sum((snr_hist_corrected - gaussian_target)[mask]**2)
    
    # 4. Optimize the loss
    from scipy.optimize import minimize
    res = minimize(loss, x0=[1.0, 0.0], bounds=[(0.1, 10), (-3, 3)])
    scale_opt, offset_opt = res.x
    return scale_opt, offset_opt


# ==================== #
def get_corrected_snr(
    snr_map: np.ndarray,
    scale: float|None = None,
    offset: float|None = None
):
    """
    See `get_snr_correction` for more information.

    Parameters
    ----------
    snr_map : np.ndarray
        2D array of SNR values.
    scale : float, optional
        Scaling factor to apply to the SNR map. If None, it will be computed
        with `get_snr_correction`.
    offset : float, optional
        Additive offset to apply to the SNR map. If None, it will be
        computed with `get_snr_correction`.

    Returns
    -------
    np.ndarray
        2D array of corrected SNR values, same shape as `snr_map`, with
        a distribution as close as possible to a gaussian between -3 and 3 sigmas.
    """
    if scale is None or offset is None:
        scale, offset = get_snr_correction(snr_map)
    snr_map_corrected = (snr_map - offset) / scale
    return snr_map_corrected



# ==================== #
def get_signal_map(
    image_array2d: np.ndarray,
    kernel: np.ndarray|str,
    inverse_weights: np.ndarray|None = None,
    target_mask: np.ndarray|None = None,
    subtract_mean: bool = True
) -> np.ndarray:
    """
    Computes the signal map of an image by convolving it with a kernel.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array of residuals (after PSF subtraction).
    kernel : np.ndarray or str
        2D kernel used for the signal estimation.
    inverse_weights : np.ndarray, optional
        2D array used to weight the image, downweighting pixels with higher noise for instance.
        The optimal weights are the inverse of the variance of the noise. Hence, you should provide
        the variance map here, or something close to it. Should be the same shape as `image_array2d`.
    target_mask : np.ndarray, optional
        When you compute an SNR map and you have an actual detection, pixels might bias
        thz azimutal mean. To avoid this, you can provide a mask of the target
        (1 where the target is, 0 elsewhere) and the azimutal mean will be estimated with those pixels masked out.
    subtract_mean : bool, optional
        Whether to subtract the azimutal mean from the image before computing the signal map. This can be helpfull
        if the SNR map is biased for some reason. By default, True. Might however not be 100%
        legit because of small sample statistics.
        
    Returns
    -------
    np.ndarray
        2D array of the signal map, same shape as `image_array2d`.

    Notes
    -----
    The signal estimator is defined as:
    ```
    S = cross_correlation(image / inverse_weights, kernel)
    ```
    """
    # 1. Get the kernel
    kernel = _get_kernel(kernel)
    kernel = make_psf_odd(kernel)

    # 2. Subtract azimutal mean so that the final SNR is not biased
    if subtract_mean:
        if target_mask is None:
            target_mask = np.zeros_like(image_array2d, dtype=bool)
        r, mean_profile = get_radial_profile(
            np.where(target_mask, np.nan, image_array2d),
            aggregate_func=nanmeanclip(), # or np.nanmedian for robustness
        )
        _, mean_2d = get_radial_profile_2D(r, mean_profile, image_array2d)
        image_array2d = image_array2d - mean_2d

    # 3. Compute the weights
    v = np.ones_like(image_array2d) if inverse_weights is None else inverse_weights

    # 4. Compute the signal map
    signal_map = fftconvolve(image_array2d / v, kernel[::-1, ::-1], mode='same')
    return signal_map



# ==================== #
def get_noise_map(
    stdperpix_map: np.ndarray,
    kernel: np.ndarray|str,
    inverse_weights: np.ndarray|None = None,
) -> np.ndarray:
    """
    Computes the noise map of an image by convolving it with a kernel.

    Parameters
    ----------
    stdperpix_map : np.ndarray
        2D array of the noise per pixel, computed from `get_stdperpix_map` for instance.
    kernel : np.ndarray or str
        2D kernel used for the noise estimation.
    inverse_weights : np.ndarray, optional
        2D array used to weight the image, downweighting pixels with higher noise for instance.
        The optimal weights are the inverse of the variance of the noise. Hence, you should provide
        the variance map here, or something close to it. Should be the same shape as `image_array2d`.
    target_mask : np.ndarray, optional
        When you compute an SNR map and you have an actual detection, pixels might bias the result.
        To avoid this, you can provide a mask of the target (1 where the target is, 0 elsewhere) and the azimutal mean will be estimated with those pixels masked out.
    nanmedstd_switch : int, optional
        The number of pixels in the annulus above which the `nanmedstd` function will be used to estimate the noise.
        Hence -1 means always `nanmedstd` and np.inf means always `np.nanstd`. By default 200.

    Notes
    -----
    FYI for the nanmedstd switch, at 5 sigmas, 100 pixels in the annulus should lead to a 8% correction.
    And 200 pixels should lead to a 4% correction. This was measured with 1e8 draws from a normal distribution.
    200 pixels should correspond to about 1 arcsecond (because of the way i define bins).

    This is the noise estimator of the signal estimator! This is not the noise per pixel!
    """
    # 1. Get the kernel
    kernel = _get_kernel(kernel)
    kernel = make_psf_odd(kernel)
    v = np.ones_like(stdperpix_map) if inverse_weights is None else inverse_weights

    # 2. Compute the noise map
    noise_map = np.sqrt(
        fftconvolve((stdperpix_map / v)**2, kernel[::-1, ::-1]**2, mode='same')
    )

    return noise_map



# ----------------------- #
# !-- Flux conversion --! #
# ----------------------- #


# ======================= #
def get_snr2flux(
    noise_map: np.ndarray,
    kernel: np.ndarray|str,
    psf: np.ndarray|str,
    inverse_weights: np.ndarray|None = None,
    scale: float = 1.0
) -> np.ndarray:
    """
    Returns the conversion factor from SNR to flux, which
    will be helpful to convert a SNR to a flux detection limit.

    Parameters
    ----------
    noise_map : np.ndarray, optional
        2D array of the noise map, computed from `get_noise_map`.
    kernel : np.ndarray or str
        2D kernel used for the signal estimation. Can be an aperture (a circular mask),
        a gaussian or a synthetic PSF. If a string is provided, it needs to be
        a valid JWST filter name (for instance "F1500W" or "F1140C") and the kernel will correspond
        to a synthetic PSF generated for that filter. The kernel does not need to be normalized.
    psf : np.ndarray or str
        Expected shape of the PSF of a source. Should be the synthetic PSF of the filter you are using.
        Sould be normalized to 1! (i.e. the response to a source of flux f should be f*psf).
    inverse_weights : np.ndarray, optional
        2D array used to weight the image, downweighting pixels with higher noise for instance.
        The optimal weights are the inverse of the variance of the noise. Hence, you should
        provide the variance map here, or something close to it. Should be the same shape as `image_array2d`.
        Defaults to None, which means no weights will be used (i.e., all pixels are equally weighted).
    scale : float, optional
        Scaling factor to apply to the SNR map. This function basically represents the dilution
        of the flux due to a PSF and the proportion of flux that falls inside the kernel. But if
        you have an additional scaling factor applied to the SNR map, it also scales the input PSF
        and hence should be provided here. By default, 1.0 (no scaling). See `get_corrected_snr` for
        more information on the scaling factor.
    
    Returns
    -------
    np.ndarray
        2D array of the conversion factor from SNR to flux, same shape as `image_array2d`.
    """

    v = np.ones_like(noise_map) if inverse_weights is None else inverse_weights

    # 1. Get the dilution and aperture correction factor
    psf = _get_kernel(psf)
    psf = make_psf_odd(psf)
    kernel = _get_kernel(kernel)
    kernel = make_psf_odd(kernel)
    # make sure thay have the same shape
    min_shape = np.min([psf.shape, kernel.shape], axis=0)
    psf = crop_to(psf, min_shape)
    kernel = crop_to(kernel, min_shape)
    kp = kernel * psf

    dilution_factor = fftconvolve(1/v, kp[::-1, ::-1], mode="same")

    return noise_map / dilution_factor * scale



# -------------------------- #
# !-- Small Sample Stats --! #
# -------------------------- #


# ========================== #
def get_neff(
    stdperpix_map: np.ndarray,
    kernel: np.ndarray|str,
    radial_masks: list[np.ndarray],
    inverse_weights: np.ndarray|None = None,
    npix_per_neff: float = 1.0
):
    """
    Computes the effective number of independant samples in each radian bin,
    which is used to compute the SNR map with small sample statistics.

    Parameters
    ----------
    stdperpix_map : np.ndarray
        2D array of the noise per pixel, computed from `get_stdperpix_map`.
    kernel : np.ndarray or str
        2D kernel used for the signal estimation.
    radial_masks : list[np.ndarray]
        List of masks defining the radial bins.
    inverse_weights : np.ndarray, optional
        2D array of the inverse weights. If not provided, it will be set to 1.0.
    npix_per_neff : float, optional
        Number of pixels par independant pixel. For instance, if the image is
        symmetric in some way, this number should be 2, as there are only half the
        number of independant pixels.
    """
    kernel = _get_kernel(kernel)
    kernel = make_psf_odd(kernel)
    assert len(radial_masks) > 0, "radial_masks must be a list of masks"
    assert all(isinstance(mask, np.ndarray) for mask in radial_masks), "radial_masks must be a list of masks"
    assert all(mask.shape == stdperpix_map.shape for mask in radial_masks), "all masks must have the same shape as noise_map"
    assert all(np.sum(mask) > 1 for mask in radial_masks), "all masks must have at least 2 pixels"
    # check that masks are a disjoint union of the image
    assert np.all(np.sum(radial_masks, axis=0) == 1), "radial_masks must be a disjoint union of the image"
    
    v = np.ones_like(stdperpix_map) if inverse_weights is None else inverse_weights

    # 1. Compute the numerator
    numerator = get_noise_map(
        stdperpix_map, kernel, v
    )**4 # no it is ^2 because there is a sqrt in noise map

    # 2. Compute the denominator
    denominator = np.zeros_like(numerator)
    for mask in radial_masks:
        nu_g = np.sum(mask) / npix_per_neff - 1  # degrees of freedom
        assert nu_g > 0, f"One of the masks is too small and has too few degrees of freedom ({nu_g}). Use bigger masks."
        denominator = denominator + fftconvolve(
            (
                stdperpix_map**2 / v**2 / np.sqrt(nu_g) * mask
            ), kernel[::-1, ::-1]**2, mode='same'
        )**2
    
    return numerator / denominator


# ========================== #
def get_tsnr(
    snr_map: np.ndarray,
    neff_map: np.ndarray
):
    """
    Computes a SNR map corrected for small sample statistics. This SNR map
    follows a gaussian distribution with a standard deviation of 1 in the null
    hypothesis (no source). An SNR of 5 in this map indicates a detection with
    5 sigma confidence, taking into account small sample statistics.

    Parameters
    ----------
    snr_map : np.ndarray
        2D array of SNR values, computed from `get_snr`.
    neff_map : np.ndarray
        2D array of the effective number of independant samples, computed from `get_neff`.

    Returns
    -------
    np.ndarray
        2D array of SNR values corrected for small sample statistics, same shape as `snr_map`.
        Pixels truly follow a gaussian distribution this time.
    """
    # compute the t-distribution SNR map
    tsnr_map = np.sign(snr_map) * norm.isf(
        student_t.sf(np.abs(snr_map), df=neff_map)
    )
    # whenver ther eis a nan, replace by the inital map (this might happen for very high or very low snr)
    tsnr_map = np.where(np.isnan(tsnr_map), snr_map, tsnr_map)
    return tsnr_map


# ========================== #
def get_fluxlim_map(
    snr_map: np.ndarray,
    neff_map: np.ndarray,
    snr2flux_map: np.ndarray,
    n_sigmas: float = 5.0,
    method: Literal["bayesian", "frequentist"] = "bayesian"
) -> np.ndarray:
    """
    Calculates the N_sigma upper limit on the flux at each pixel, taking into account
    small sample statistics.

    Parameters
    ----------
    snr_map : np.ndarray
        2D array of SNR values, computed from `get_snr` (not `get_tsnr`).
    neff_map : np.ndarray
        2D array of the effective number of independant samples, computed from `get_neff`.
    snr2flux_map : np.ndarray
        2D array of the conversion factor from SNR to flux, computed from `get_snr2flux`.
    n_sigmas : float, optional
        Number of standard deviations for the upper limit. Default is 5.0.

    Returns
    -------
    np.ndarray
        2D array of the upper limit on the flux at each pixel, same shape as the input arrays.

    Notes
    -----
    If you do not want to take small sample statistics into account, put and `neff_map` of a very large number.
    If you want detection limits instead of upper limits, put an `snr_map` of 0.
    """
    alpha = norm.sf(n_sigmas) # significance level

    if method == "bayesian":
        return snr2flux_map * (
            snr_map + student_t.isf(
                alpha * student_t.cdf(snr_map, df=neff_map),
                df=neff_map
            )
        )
    elif method == "frequentist":
        return snr2flux_map * (
            # snr_map + student_t.ppf(
            #     norm.isf(alpha),
            #     df=neff_map
            # )
            snr_map + student_t.isf(
                alpha,
                df=neff_map
            )
        )

    else:
        raise ValueError(f"Invalid method: {method}. Must be 'bayesian' or 'frequentist'.")


# ========================== #
def get_flux(
    snr_map: np.ndarray,
    neff_map: np.ndarray,
    snr2flux_map: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Measures the flux from the residuals.

    Parameters
    ----------
    snr_map : np.ndarray
        2D array of SNR values, computed from `get_snr` (not `get_tsnr`).
    neff_map : np.ndarray
        2D array of the effective number of independant samples, computed from `get_neff`.
    snr2flux_map : np.ndarray
        2D array of the conversion factor from SNR to flux, computed from `get_snr2flux`.
    
    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        A tuple of three 2D arrays: flux, sigma_upper, sigma_lower (negative).
    """
    flux = get_fluxlim_map(snr_map, neff_map, snr2flux_map, n_sigmas=0)
    flux_upper = get_fluxlim_map(snr_map, neff_map, snr2flux_map, n_sigmas=1)
    flux_lower = get_fluxlim_map(snr_map, neff_map, snr2flux_map, n_sigmas=-1)
    return flux, flux_upper - flux, flux_lower - flux



# --------------- #
# !-- Kernels --! #
# --------------- #


# =============== #
def get_aperture_kernel(
    aperture_radius: float = 0.5,
    pixel2arcsec: float = 0.11,
    fov_pixels: int = 255
):
    """
    Returns a Heavyside kernel with the specified radius (one inside, zero outside).

    Parameters
    ----------
    aperture_radius : float, optional
        Radius of the aperture in arcseconds. Default is 0.5 arcseconds.
    pixel2arcsec : float, optional
        Pixel scale (in arcseconds/pixel), by default 0.11. If set to 1, provide
        the radius in pixels instead of arcseconds.
    fov_pixels : int, optional
        Field of view in pixels. Default is 255.
    """
    fov_pixels = fov_pixels - fov_pixels % 2 + 1 # make sure fov_pixels is odd
    rgrid = RGrid(Nx=fov_pixels, dx=1, unit="pixel")
    kernel = rgrid.rr * pixel2arcsec <= aperture_radius
    return kernel.astype(float)



# =============== #
def get_gaussian_kernel(
    sigma: float = 0.5,
    pixel2arcsec: float = 0.11,
    fov_pixels: int = 255
):
    """
    Returns a 2D Gaussian kernel with the specified standard deviation.

    Parameters
    ----------
    sigma : float, optional
        Standard deviation of the Gaussian in arcseconds. Default is 0.5 arcseconds.
    pixel2arcsec : float, optional
        Pixel scale (in arcseconds/pixel), by default 0.11. If set to 1, provide the sigma in pixels instead of arcseconds.
    fov_pixels : int, optional
        Field of view in pixels. Default is 255.
    """
    fov_pixels = fov_pixels - fov_pixels % 2 + 1 # make sure fov_pixels is odd
    rgrid = RGrid(Nx=fov_pixels, dx=1, unit="pixel")
    kernel = np.exp(-0.5 * (rgrid.rr * pixel2arcsec / sigma) ** 2)
    return kernel



# -------------------- #
# !-- Transmission --! #
# -------------------- #


# ==================== #
def get_alignment_transmission_map(
    companion_psf:np.ndarray,
    stellar_psf:np.ndarray = None,
    kernel:np.ndarray|str = None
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
    have odd shapes. The actual required transmission map might however need to be of even shape. If the output
    does not have the right shape, use `make_psf_even` and `make_psf_odd` on the output to change its shape.
    """
    if stellar_psf is None:
        stellar_psf = companion_psf
    assert companion_psf.shape == stellar_psf.shape, "Companion PSF and stellar PSF must have the same shape."

    # 1. Get the kernel
    if isinstance(kernel, str):
        kernel = _get_kernel(kernel)
    elif kernel is None:
        kernel = companion_psf

    companion_psf = make_psf_odd(companion_psf)
    stellar_psf = make_psf_odd(stellar_psf)
    kernel = make_psf_odd(kernel)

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
    Tr_map = make_psf_even(Tr_map)

    return Tr_map



# ==================== #
def get_std_transmission_map(
    image_array2d: np.ndarray,
    psf: np.ndarray|str,
    bins: list[np.ndarray]|tuple[float, int] = (1, 1),
    n_sigmas: float = 5.0,
    symmetric = True
):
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
    r, count_profile = get_radial_profile(
        np.ones_like(image_array2d, dtype=float),
        aggregate_func=np.sum,
        bins=bins
    )

    # 2. Find how much flux of the PSF falls in each annulus
    companion_psf = _get_kernel(psf)
    companion_inmask_var = []
    for _r in r:
        mask_1pix = RGrid.from_image(companion_psf).to_pixel().mask(
            r_min=_r-0.5, r_max=_r+0.5, x_offset=-_r,
            x_min=0 if symmetric else None
        ) # shift the mask instead of the PSF, faster
        companion_inmask_var.append(np.var(companion_psf[mask_1pix]))

    companion_inmask_var = np.array(companion_inmask_var)
    _, companion_inmask_var = get_radial_profile_2D(r, companion_inmask_var, image_array2d, pixel2arcsec=1)
    dilution_factor_squared = np.sum(companion_psf**2)

    return np.sqrt(
        1 - (n_sigmas**2) * (companion_inmask_var / dilution_factor_squared)
    )




# --------------------------- #
# !-- Symmetry Correction --! #
# --------------------------- #


# ==================== #
def get_noise_symcorr_map(
    stdperpix_map: np.ndarray,
    kernel: np.ndarray|str,
    inverse_weights: np.ndarray|None = None,
    max_r_pix: float|None = None
) -> np.ndarray:
    """
    The function `get_noise_map` assumes that the pixels are uncorrelated.
    However, in practice, we sometimes have symmetric residuals due to a speckle
    mitigation step. Symmetric pixels are 100% correlated, and if the kernel,
    during the computation of the signal, falls on pixels on both sides of the
    center of the image, the noise will be underestimated (so this is only an issue
    at small separations). This function compute a correction that needs to be added
    to the noise map to account for this effect in the SNR definition.

    Parameters
    ----------
    stdperpix_map : np.ndarray
        2D array of the noise per pixel, computed from `get_stdperpix_map`.
    kernel : np.ndarray or str
        2D kernel used for the signal estimation.
    inverse_weights : np.ndarray, optional
        2D array used to weight the image, downweighting pixels with higher noise for instance.
    max_r_pix : float, optional
        Maximum radius (in pixels) to apply the correction. Beyond this radius, the correction will be set to 0.
       This should roughly correspond to size from which the kernel squared is effectively zero.
       If None, will be set to the maximum radius when the kernel squared is > 0.
    """
    assert stdperpix_map.shape[0]%2 == 0 and stdperpix_map.shape[1]%2 == 0, "stdperpix_map must have even shape (otherwise you cant apply symmetry anyway)."

    # 1. Get the kernel and the mask
    kernel = _get_kernel(kernel)
    kernel = make_psf_even(kernel)

    try:
        kernel = pad_to(kernel, stdperpix_map.shape)
    except ValueError:
        raise ValueError(f"Unable to pad kernel of shape {kernel.shape} to stdperpix_map of shape {stdperpix_map.shape}. Please provide a kernel that is smaller than the image and has the same parity, or even better the same shape.")
    
    rgrid = RGrid.from_image(kernel).to_pixel()
    if max_r_pix is None:
        max_r_pix = np.max(rgrid.rr[kernel**2 / (kernel**2).max() > 1e-3])
    mask = rgrid.rr <= max_r_pix

    # 2. Compute the correction map
    v = np.ones_like(stdperpix_map) if inverse_weights is None else inverse_weights
    xx = rgrid.xx[mask]
    yy = rgrid.yy[mask]
    corrections = []

    for dx, dy in zip(xx, yy):
        # > a. Compute shifted kernel
        kernel_shifted = shift_image(kernel, dx=dx, dy=dy) # k_r(u)  = k(r-u)
        kernel_shifted_opposite = shift_image(kernel[::-1, ::-1], dx=-dx, dy=-dy) # k'_r(u) = k(r+u)
        # > b. Compute the correction
        correction = np.sum(
            kernel_shifted * kernel_shifted_opposite * stdperpix_map**2 / v**2
        )
        corrections.append(correction)
    
    # 3. Fill the correction map
    correction_map = np.zeros_like(stdperpix_map)
    correction_map[mask] = corrections

    return np.sqrt(correction_map)




# ---------------- #
# !-- Wrappers --! #
# ---------------- #


# ================ #
def get_snr_analysis(
    # 1. Shared parameters
    image_array2d: np.ndarray,
    kernel: np.ndarray|str,
    inverse_weights: np.ndarray|None = None,
    target_mask: np.ndarray|None = None,
    # 2. Signal parameters
    subtract_mean: bool = True,
    symmetric: bool|None = None,
    # 3. Noise parameters
    bins: list[np.ndarray]|tuple[float, int] = (1, 1),
    nanmedstd_switch: int = 200,
    interpolation:Literal['linear', 'nearest', 'quadratic', 'cubic']|None = None,
    bin_center_func:callable = np.median,
    # 4. SNR parameters
    correct_snr: bool = True,
    # 5. Small sample statistics parameters
    npix_per_neff: float = None,
    neff: float|None = None,
    # 6. Detection limit parameters
    companion_psf: np.ndarray|str = None,
    n_sigmas: float = 5.0
) -> dict:
    """
    Wrapper function saving stuff through the computation of SNR maps and detection
    limits for a given residual image.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the residuals, for which the null hypothesis
        (no companion) is to be tested.
    kernel : np.ndarray or str
        2D kernel used for the signal estimation. Can be an aperture (a circular mask),
        a gaussian or a synthetic PSF. If a string is provided, it needs to be
        a valid JWST filter name (for instance "F1500W" or "F1140C") and the kernel will correspond
        to a synthetic PSF generated for that filter. The kernel does not need to be normalized.
    inverse_weights : np.ndarray, optional
        2D array used to weight the image, downweighting pixels with higher noise for instance.
        The optimal weights are the inverse of the variance of the noise. Hence, you should provide
        the variance map here, or something close to it. Should be the same shape as `image_array2d`,
        but should not be estimated from the image itself (otherwise you will bias the SNR map).
    companion_psf : np.ndarray or str, optional
        Expected shape of the PSF of a source. Should be the synthetic PSF of the filter you are using.
        Sould be normalized to 1! (i.e. the response to a source of flux f should be f*psf). If None,
        the kernel will be used instead (and normalized to 1).
    target_mask : np.ndarray, optional
        2D array of the same shape as `image_array2d`, with 1s for pixels that should be masked (e.g.
        the location of a companion) and 0s for pixels that should not be masked.
    subtract_mean : bool, optional
        Whether to subtract the (azimutal) mean of the image before computing the SNR map. Default is True.
    symmetric : bool, optional
        Whether the image is symmetric or not (in that case, ddofs are only half the pixels). If None, it will be automatically determined from the
        image. Default is None.
    bins : list or tuple, optional
        If a list, it should contain the bin edges for the radial bins. If a tuple, it should contain the bin size and the number of bins.
        Default is (1, 1), which means 1 pixel bins.
    nanmedstd_switch : int, optional
        Number of pixels in a bin below which the standard deviation is computed with `np.nanstd` instead of `scipy.stats.nanmedian`. Default is 200.
    interpolation : str, optional
        Interpolation method to use for the radial profile. Can be 'linear', 'nearest', 'quadratic' or 'cubic'. If None, no interpolation will be
        applied, and the radial profile value for a pixel will be the value of the bin it belongs to. Default is None.
    bin_center_func : callable, optional
        Function to use to compute the center of each bin. Default is `np.median`.
    correct_snr : bool, optional
        Whether to correct the SNR map in case correlations (for instance large scale detector
        homogeneities) are present in the image. Default is True. THis is applied to the whole image
        (not per-bin) and hence it does not suffer from small sample statistics.
    npix_per_neff : float, optional
        Number of pixels per independant pixel. For instance, if the image is symmetric, this number should be 2,
        as there are only half the number of independant pixels. If None, it will be set to 2 if the image is symmetric,
        and 1 otherwise.
    neff : float, optional
        Effective number of independant samples. If None, it will be computed from the image and
        the kernel. If provided, it will be used instead of the computed value. This is useful if you want to
        use a fixed value for the whole image, for instance if you want to compare detection limits with
        and without small sample statistics, you can disable them by putting a huge number here (like 1e4).
    n_sigmas : float, optional
        Number of standard deviations for the detection limit. Default is 5.0.
    
        
    Returns
    -------
    dict
        A dictionary containing the following keys:
        - "signal_map": 2D array of the signal map.
        - "stdperpix_map": 2D array of the noise per pixel map.
        - "noise_map": 2D array of the noise map.
        - "snr_map": 2D array of the SNR map.
        - "snr_map_corrected": 2D array of the corrected SNR map.
        - "neff_map": 2D array of the effective number of independant samples map.
        - "tsnr_map": 2D array of the SNR map corrected for small sample statistics.
        - "target_snr": float, the maximum SNR in the target mask (or in the whole image if no target mask is provided).
        - "snr2flux_map": 2D array of the conversion factor from SNR to flux map.
        - "flux_map": 2D array of the flux map.
        - "flux_upper_map": 2D array of the upper flux limit map.
        - "flux_lower_map": 2D array of the lower flux limit map.
        - "fluxlim_map": 2D array of the upper flux limit map. Equivalent to "flux_upper_map" but for 5 sigmas instead of 1.
        - "detlim_map": 2D array of the upper flux limit map. Does not take into account the measured SNR.
        - "detlim_profile_radii": 1D array of the radii of the detection limit profile, in pixels.
        - "detlim_profile_values": 1D array of the values of the detection limit profile.
        - "n_sigmas": float, the number of standard deviations for the detection limit.
        - "scale": float, the scale factor used to correct the SNR map.
        - "offset": float, the offset used to correct the SNR map.
        - "symmetric": bool, whether the image is symmetric or not.

    Notes
    -----
    This does not take into account any attenuation of the input source. You need to multiply the
    detection limits with `get_alignment_transmission_map` and `get_std_transmission_map` to take into account
    the attenuation of the source due to the alignment step and higher noise due to the presence of a PSF in the image.
    """
    # 1. Parse inputs
    kernel = _get_kernel(kernel)
    kernel = make_psf_odd(kernel)
    v = np.ones_like(image_array2d) if inverse_weights is None else inverse_weights
    if companion_psf is None:
        companion_psf = kernel / np.sum(kernel)
    if symmetric is None:
        symmetric = np.allclose(
            image_array2d - np.rot90(image_array2d, 2), 0, atol = 1e-9*np.nanmax(image_array2d)
        )
    if target_mask is None:
        target_mask = np.zeros_like(image_array2d, dtype=bool)

    # 2. Get the radial bins
    radial_masks = get_radial_masks(image_array2d, bin_size=bins[0], bin_subdivision=bins[1])
    
    # 3. Compute the signal map
    signal_map = get_signal_map(
        image_array2d,
        kernel,
        inverse_weights=v,
        target_mask=target_mask,
        subtract_mean=subtract_mean
    )

    # 4. Compute the noise map
    stdperpix_map = get_stdperpix_map(
        image_array2d,
        radial_masks=radial_masks,
        target_mask=target_mask,
        nanmedstd_switch=nanmedstd_switch,
        interpolation=interpolation,
        bin_center_func=bin_center_func
    )
    noise_map = get_noise_map(
        stdperpix_map,
        kernel,
        inverse_weights=v
    )

    if symmetric:
        noise_symcorr_map = get_noise_symcorr_map(
            stdperpix_map,
            kernel,
            inverse_weights=v
        )
        noise_map = np.sqrt(noise_map**2 + noise_symcorr_map**2)
    if npix_per_neff is None:
        npix_per_neff = 2 if symmetric else 1

    # 5. Compute the SNR map
    snr_map = get_snr(
        signal_map,
        noise_map
    )
    scale, offset = get_snr_correction(snr_map) if correct_snr else (1.0, 0.0)
    snr_map_corrected = get_corrected_snr(
        snr_map,
        scale=scale,
        offset=offset
    )

    # 6. Include small sample statistic correction
    if neff is None:
        neff_map = get_neff(
            stdperpix_map,
            kernel,
            radial_masks,
            inverse_weights=v,
            npix_per_neff=npix_per_neff
        )
    else:
        neff_map = np.ones_like(image_array2d) * neff
    tsnr_map = get_tsnr(
        snr_map_corrected,
        neff_map
    )
    target_snr = np.max(tsnr_map[target_mask]) if np.any(target_mask) else np.max(tsnr_map)

    # 7. Compute the SNR to flux conversion map
    snr2flux_map = get_snr2flux(
        noise_map,
        kernel,
        companion_psf,
        inverse_weights=v,
        scale=scale
    )
    flux_map, flux_upper_map, flux_lower_map = get_flux(
        snr_map_corrected,
        neff_map,
        snr2flux_map
    )
    fluxlim_map = get_fluxlim_map(
        snr_map_corrected,
        neff_map,
        snr2flux_map,
        n_sigmas=n_sigmas
    )
    detlim_map = get_fluxlim_map(
        0,
        neff_map,
        snr2flux_map,
        n_sigmas=n_sigmas
    )

    # 8. Convert detection limits to 1D
    r, detlim_profile = get_radial_profile(
        detlim_map,
        aggregate_func=np.nanmedian,
        bins=bins,
        bin_center_func=bin_center_func,
        pixel2arcsec=1
    )

    # 9. Build the output dictionnary
    return {
        "signal_map": signal_map,
        "stdperpix_map": stdperpix_map,
        "noise_map": noise_map,
        "snr_map": snr_map,
        "snr_map_corrected": snr_map_corrected,
        "neff_map": neff_map,
        "tsnr_map": tsnr_map,
        "target_snr": target_snr,
        "snr2flux_map": snr2flux_map,
        "flux_map": flux_map,
        "flux_upper_map": flux_upper_map,
        "flux_lower_map": flux_lower_map,
        "fluxlim_map": fluxlim_map,
        "detlim_map": detlim_map,
        "detlim_profile_radii": r,
        "detlim_profile_values": detlim_profile,
        "n_sigmas": n_sigmas,
        "scale": scale,
        "offset": offset,
        "symmetric": symmetric
    }
    


# ==================== #
def get_wsnr(
    # 1. Shared parameters
    image_array2d: np.ndarray,
    kernel: np.ndarray|str,
    inverse_weights: np.ndarray|None = None,
    target_mask: np.ndarray|None = None,
    # 2. Signal parameters
    subtract_mean: bool = True,
    symmetric: bool|None = None,
    # 3. Noise parameters
    bins: list[np.ndarray]|tuple[float, int] = (1, 1),
    nanmedstd_switch: int = 200,
    interpolation:Literal['linear', 'nearest', 'quadratic', 'cubic']|None = None,
    bin_center_func:callable = np.median,
    # 4. SNR parameters
    correct_snr: bool = True
):
    """
    Wrapper function that computes the SNR for a given residual image, without taking into
    account small sample statistics.

    See `get_snr_analysis` for a description of the parameters.
    """
    return get_snr_analysis(
        image_array2d=image_array2d,
        kernel=kernel,
        inverse_weights=inverse_weights,
        target_mask=target_mask,
        subtract_mean=subtract_mean,
        symmetric=symmetric,
        bins=bins,
        nanmedstd_switch=nanmedstd_switch,
        interpolation=interpolation,
        bin_center_func=bin_center_func,
        correct_snr=correct_snr,
    )["snr_map_corrected"]

# ==================== #
def get_wtsnr(
    # 1. Shared parameters
    image_array2d: np.ndarray,
    kernel: np.ndarray|str,
    inverse_weights: np.ndarray|None = None,
    target_mask: np.ndarray|None = None,
    # 2. Signal parameters
    subtract_mean: bool = True,
    symmetric: bool|None = None,
    # 3. Noise parameters
    bins: list[np.ndarray]|tuple[float, int] = (1, 1),
    nanmedstd_switch: int = 200,
    interpolation:Literal['linear', 'nearest', 'quadratic', 'cubic']|None = None,
    bin_center_func:callable = np.median,
    # 4. SNR parameters
    correct_snr: bool = True,
    # 5. Small sample statistics parameters
    npix_per_neff: float = None,
    neff: float|None = None,
):
    """
    Wrapper function that computes the SNR for a given residual image, taking into
    account small sample statistics.

    See `get_snr_analysis` for a description of the parameters.
    """
    return get_snr_analysis(
        image_array2d=image_array2d,
        kernel=kernel,
        inverse_weights=inverse_weights,
        target_mask=target_mask,
        subtract_mean=subtract_mean,
        symmetric=symmetric,
        bins=bins,
        nanmedstd_switch=nanmedstd_switch,
        interpolation=interpolation,
        bin_center_func=bin_center_func,
        correct_snr=correct_snr,
        npix_per_neff=npix_per_neff,
        neff=neff,
    )["tsnr_map"]


# =================== #
def get_wdetlim_map(
    which: Literal["fluxlim", "detlim"],
    # 1. Shared parameters
    image_array2d: np.ndarray,
    kernel: np.ndarray|str,
    inverse_weights: np.ndarray|None = None,
    target_mask: np.ndarray|None = None,
    # 2. Signal parameters
    subtract_mean: bool = True,
    symmetric: bool|None = None,
    # 3. Noise parameters
    bins: list[np.ndarray]|tuple[float, int] = (1, 1),
    nanmedstd_switch: int = 200,
    interpolation:Literal['linear', 'nearest', 'quadratic', 'cubic']|None = None,
    bin_center_func:callable = np.median,
    # 4. SNR parameters
    correct_snr: bool = True,
    # 5. Small sample statistics parameters
    npix_per_neff: float = None,
    neff: float|None = None,
    # 6. Detection limit parameters
    companion_psf: np.ndarray|str = None,
    n_sigmas: float = 5.0
):
    """
    Wrapper function that computes the detection limit for a given residual image, taking into account small sample statistics.

    See `get_snr_analysis` for a description of the parameters.
    """
    return get_snr_analysis(
        image_array2d=image_array2d,
        kernel=kernel,
        inverse_weights=inverse_weights,
        target_mask=target_mask,
        subtract_mean=subtract_mean,
        symmetric=symmetric,
        bins=bins,
        nanmedstd_switch=nanmedstd_switch,
        interpolation=interpolation,
        bin_center_func=bin_center_func,
        correct_snr=correct_snr,
        npix_per_neff=npix_per_neff,
        neff=neff,
        companion_psf=companion_psf,
        n_sigmas=n_sigmas
     )[f"{which}_map"]


def get_wflux_map(
    # 1. Shared parameters
    image_array2d: np.ndarray,
    kernel: np.ndarray|str,
    inverse_weights: np.ndarray|None = None,
    target_mask: np.ndarray|None = None,
    # 2. Signal parameters
    subtract_mean: bool = True,
    symmetric: bool|None = None,
    # 3. Noise parameters
    bins: list[np.ndarray]|tuple[float, int] = (1, 1),
    nanmedstd_switch: int = 200,
    interpolation:Literal['linear', 'nearest', 'quadratic', 'cubic']|None = None,
    bin_center_func:callable = np.median,
    # 4. SNR parameters
    correct_snr: bool = True,
    # 5. Small sample statistics parameters
    npix_per_neff: float = None,
    neff: float|None = None,
    # 6. Detection limit parameters
    companion_psf: np.ndarray|str = None,
):
    """
    Wrapper function that computes the flux map for a given residual image, taking into account small sample statistics.

    See `get_snr_analysis` for a description of the parameters.
    """
    out = get_snr_analysis(
        image_array2d=image_array2d,
        kernel=kernel,
        inverse_weights=inverse_weights,
        target_mask=target_mask,
        subtract_mean=subtract_mean,
        symmetric=symmetric,
        bins=bins,
        nanmedstd_switch=nanmedstd_switch,
        interpolation=interpolation,
        bin_center_func=bin_center_func,
        correct_snr=correct_snr,
        npix_per_neff=npix_per_neff,
        neff=neff,
        companion_psf=companion_psf,
    )

    return out["flux_map"], out["flux_upper_map"], out["flux_lower_map"]
    

