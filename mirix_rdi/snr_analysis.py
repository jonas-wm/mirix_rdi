



from typing import NamedTuple
import numpy as np
from typing import Literal

from oakley import *


class SNRAnalysis(NamedTuple):
    """
    A class to handle the outputs of the SNR analysis
    and display them in a convenient way.

    Attributes
    ----------
    snr_map : np.ndarray
    scale : float
    offset : float
    noise_map : np.ndarray
    noise_symcorr_map : np.ndarray
    neff_map : np.ndarray
    tsnr_map : np.ndarray
    snr2flux_map : np.ndarray
    fluxlim_map : np.ndarray
    flux_map : np.ndarray
    flux_upper_map : np.ndarray
    flux_lower_map : np.ndarray
    snr_val : float
    tsnr_val : float
    r : np.ndarray
    detlim_curve : np.ndarray

    Use `tsnr_map` for the most accurate SNR map (corrected
    for small sample statistics).
    """


    # 1. Outputs
    snr_map: np.ndarray
    """
    The SNR map, computed from the residuals, the kernel and the weights.
    This map is not corrected for small sample statistics, and follows a Student's
    t-distribution with `neff_map` degrees of freedom.

    The map is however already corrected for `scale` and `offset` who mitigate
    large scale correlations in the detector.
    """

    scale: float
    """
    The `snr_map` is obtained from the ideal SNR map in absence of correlations, by
    applying a linear transformation: `snr_map = (snr_map_ideal-offset)/scale`.
    """

    offset: float
    """
    The `snr_map` is obtained from the ideal SNR map in absence of correlations, by
    applying a linear transformation: `snr_map = (snr_map_ideal-offset)/scale`.
    """

    stdperpix_map: np.ndarray
    """
    The standard deviation of the noise per pixel. The noise map will
    be derived from there.
    """

    signal_map: np.ndarray
    """
    The estimated signal map.
    """

    noise_map: np.ndarray
    r"""
    The estimated noise map $\sigma_S$ of the signal estimator $S$.
    """

    noise_symcorr_map: np.ndarray
    """
    In case the input image is symmetric, symmetric pixels are 100% correlated, which
    needs to be taken into account in the noise map. `noise_map = (noise_map_ideal**2 + noise_symcorr_map**2)**0.5`.
    """

    neff_map: np.ndarray
    """
    The effective number of independant samples at each pixel, which is used to compute the SNR map with small sample statistics.
    """
    tsnr_map: np.ndarray
    """
    A truly Gaussian SNR (corrected for small sample statistics) in case of gaussian residuals. This map follows a Gaussian distribution
    with a standard deviation of 1 in the null hypothesis (no source).
    """
    snr2flux_map: np.ndarray
    """
    Converts the SNR map (not the one corrected for small sample statistics) to a flux map.
    """
    fluxlim_map: np.ndarray
    """
    An upper limit on the flux of potential companions. In any pixel, no source with a flux higher
    than this value can be present at the given confidence level.
    """
    flux_map: np.ndarray
    """
    The estimated flux map.
    """
    flux_upper_map: np.ndarray
    """
    The upper uncertainty (>0) on the flux map.
    """
    flux_lower_map: np.ndarray
    """
    The lower uncertainty (<0) on the flux map.
    """

    snr_val: float
    """
    Maximum SNR value in the `snr_map`, inside the target mask (if provided, otherwise
    in the whole image).
    """
    tsnr_val: float
    """
    Maximum SNR value in the `tsnr_map`, inside the target mask (if provided, otherwise 
    in the whole image).
    """
    r: np.ndarray
    """
    The radial distances at which the detection limits were computed.
    In pixels.
    """
    detlim_curve: np.ndarray
    """
    The detection limits as a function of separation, in flux units.
    """
    detlim_map: np.ndarray
    """
    The detection limit map in each pixel.
    """
    
    # 2. Inputs
    image_array2d: np.ndarray
    """
    The input residuals.
    """
    kernel: np.ndarray
    """
    The kernel used for the signal estimation. Should be as close as popssible to
    the expected PSF of a companion.
    """
    inverse_weights: np.ndarray
    """
    Weights used to downweight pixels with higher noise. Should be the inverse of the variance of the noise,
    but as you do not know the true variance of the noise, you should provide something close to it
    (you should not estimate it directly from the image, otherwise you will dramatically bias the SNR map).
    """
    target_mask: np.ndarray
    """
    Region to exclude when computing the azimuthal noise. Otherwise, the presence of a source
    will bias the noise estimation and hence the SNR map.
    """
    subtract_mean: bool
    """
    Whether to subtract an azimuthal mean from the image before computing the SNR.
    Does not bias the SNR statistics too much.
    """
    symmetric: bool
    """
    Whether the image was considered to be symmetric or not.
    """
    radial_masks: list[np.ndarray]
    """
    The radial bins used to compute the azimuthal noise.
    """
    nanmedstd_switch: int
    """
    For masks with this number of pixels and more, the standard deviation is computed with
    `nanmedabs` instead of `nanstd`. This is more robust to outliers, but more prone to
    bias if the number of pixels is too small (hence the switch).
    """
    interpolation:Literal['linear', 'nearest', 'quadratic', 'cubic']|None
    """
    Choice of interpolation method when making a 2D azimuthal noise map out of a 1D profile.
    If None, no interpolation is applied and the value of a pixel is the value of the bin it belongs to.
    Seems to be the most stable choice.
    """
    npix_per_neff: float|None
    """
    How to count the number of degrees of freedom in a mask.
    """
    companion_psf: np.ndarray
    """
    The expected PSF of a companion, used to translate SNR to acutal physical flux.
    """
    n_sigmas: float
    """
    Number of standard deviations for the detection limit and flux limit. Default is 5.0.
    """

    def display(self):
        Message(f"{cstr('SNRAnalysis'):gb} object:", "#").list({
            "SNR Value": self.snr_val,
            "T-SNR Value": self.tsnr_val,
            "Scale": self.scale,
            "Offset": self.offset,
            "Symmetric": self.symmetric,
            "NaNmedstd switch": self.nanmedstd_switch,
            "Interpolation": self.interpolation,
            "Number of pixels per neff": self.npix_per_neff,
            "Number of sigmas": self.n_sigmas,
        })
