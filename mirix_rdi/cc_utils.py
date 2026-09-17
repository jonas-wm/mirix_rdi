
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import copy

class DetlimShaper:

    def __init__(
        self,
        r: np.ndarray,
        detlim: np.ndarray,
        stellar_flux: float,
        exposure_time: float
    ):
        assert np.all(r >= 0), "All separation values must be non negative."
        invalid_mask = r == 0
        r = copy.deepcopy(r)
        r[invalid_mask] = np.nanmin(r[~invalid_mask]) * 0.5

        self._logr = np.log(r)
        self._logdetlim = np.log(detlim)
        self.stellar_flux = stellar_flux
        self.exposure_time = exposure_time

        self.a1, self.b1, self.b2 = self.fit_shape()


    # ------------------------ #
    # !-- Parametric Shape --! #
    # ------------------------ #

    @staticmethod
    def shaper(logr: np.ndarray, a1: float, b1: float, b2: float) -> np.ndarray:
        """
        Parametric model for the shape of the detection limit curve
        (a power law in the PSF, a constant background at large separations).

        Parameters
        ----------
        logr : np.ndarray
            Natural logarithm of the separation (in arcseconds).
        
        Returns
        -------
        logdetlim : np.ndarray
            Natural logarithm of the detection limit (in Jy).
        """
        return np.maximum(b1 - a1 * logr, b2)

    def fit_shape(self) -> tuple[float, float, float]:
        popt, _ = curve_fit(
            self.shaper,
            self._logr,
            self._logdetlim,
            p0=(1.0, np.max(self._logdetlim), np.nanmedian(self._logdetlim)),
        )

        return popt[0], popt[1], popt[2]


    # --------------------- #
    # !-- Extrapolation --! #
    # --------------------- #

    def get_extrapolated_shape(
        self,
        stellar_flux: float = None,
        exposure_time: float = None
    ) -> tuple[np.ndarray, np.ndarray]:
        # 1. Get the applied modifications
        flux_ratio = (
            stellar_flux / self.stellar_flux
            if stellar_flux is not None
            else 1.0
        )
        exposure_factor = (
            np.sqrt(self.exposure_time / exposure_time)
            if exposure_time is not None
            else 1.0
        )

        # 2. Scale b1 and b2 according to the modifications
        b1_scaled = self.b1 + np.log(flux_ratio)
        b2_scaled = self.b2 + np.log(exposure_factor)

        # 3. Get the detection limit shapes
        detlim_shape = self.shaper(self._logr, self.a1, self.b1, self.b2)
        extrapolated_shape = self.shaper(self._logr, self.a1, b1_scaled, b2_scaled)
        return detlim_shape, extrapolated_shape


    def extrapolate(
        self,
        stellar_flux: float = None,
        exposure_time: float = None,
    ):
        """
        Extrapolate a given detection limit curve to a new stellar flux and/or exposure time.

        Parameters
        ----------
        stellar_flux : float, optional
            New stellar flux (in Jy) to scale the detection limit curve. If None, no scaling is applied.
        exposure_time : float, optional
            New exposure time (in seconds) to scale the detection limit curve. If None, no scaling is applied.
        
        Returns
        -------
        detlim_extrapolated : np.ndarray
            Extrapolated detection limit curve (in Jy) at the original separations.
        """
        # 1. Get the applied modifications
        detlim_shape, extrapolated_shape = self.get_extrapolated_shape(
            stellar_flux=stellar_flux,
            exposure_time=exposure_time
        )
        logdetlim_extrapolated = self._logdetlim + extrapolated_shape - detlim_shape

        return np.exp(logdetlim_extrapolated)


    def plot(
        self,
        stellar_flux: float = None,
        exposure_time: float = None
    ):
        """
        Plots the extrapolation process for the detection limit curve.
        """
        if stellar_flux is None:
            stellar_flux = self.stellar_flux
        if exposure_time is None:
            exposure_time = self.exposure_time

        plt.figure(figsize=(15, 4))
        plt.subplot(1, 3, 1)
        plt.plot(np.exp(self._logr), np.exp(self._logdetlim), color="red", label="Original Detection Limit")
        # add the shape
        detlim_shape = self.shaper(self._logr, self.a1, self.b1, self.b2)
        plt.plot(np.exp(self._logr), np.exp(detlim_shape), color="goldenrod", linestyle="--", label="Original Shape")
        #plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("Separation [arcsec]")
        plt.ylabel("Detection Limit [Jy]")
        plt.title("Original Detection Limit and Shape")
        plt.legend()

        plt.subplot(1, 3, 2)
        # get the new shape
        detlim_shape, extrapolated_shape = self.get_extrapolated_shape(
            stellar_flux=stellar_flux,
            exposure_time=exposure_time
        )
        plt.plot(np.exp(self._logr), np.exp(detlim_shape), color="goldenrod", linestyle="--", label="Original Shape")
        plt.plot(np.exp(self._logr), np.exp(extrapolated_shape), color="darkcyan", linestyle="--", label="Extrapolated Shape")
        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("Separation [arcsec]")
        plt.ylabel("Detection Limit [Jy]")
        plt.legend()
        plt.title("Shape Extrapolation")

        plt.subplot(1, 3, 3)
        detlim_extrapolated = self.extrapolate(
            stellar_flux=stellar_flux,
            exposure_time=exposure_time
        )
        plt.plot(np.exp(self._logr), detlim_extrapolated, color="darkblue", label="Extrapolated Detection Limit")
        plt.plot(np.exp(self._logr), np.exp(extrapolated_shape), color="darkcyan", linestyle="--", label="Extrapolated Shape")
        plt.plot(np.exp(self._logr), np.exp(detlim_shape), color="goldenrod", linestyle="--")
        #plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("Separation [arcsec]")
        plt.ylabel("Detection Limit [Jy]")
        plt.title("Extrapolated Detection Limit")
        plt.legend()
        plt.tight_layout()
        plt.show()


        
def extrapolate_detlim(
    r: np.ndarray,
    detlim: np.ndarray,
    stellar_flux: float,
    exposure_time: float,
    new_stellar_flux: float = None,
    new_exposure_time: float = None,
    show: bool = False
) -> np.ndarray:
    """
    Extrapolate a given detection limit curve to a new stellar flux and/or exposure time.

    Parameters
    ----------
    r : np.ndarray
        Separation values (in arcseconds).
    detlim : np.ndarray
        Detection limit values (in Jy).
    stellar_flux : float
        Original stellar flux (in Jy, or in the same unit as the new stellar flux).
    exposure_time : float
        Original exposure time (in seconds, or in the same unit as the new exposure time).
    new_stellar_flux : float, optional
        New stellar flux (in Jy, or in the same unit as the original stellar flux) to scale the detection limit curve. If None, no scaling is applied.
    new_exposure_time : float, optional
        New exposure time (in seconds, or in the same unit as the original exposure time) to scale the detection limit curve. If None, no scaling is applied.
    show : bool, optional
        If True, plots the original and extrapolated detection limit curves along with their shapes. Default is False.
    
    Returns
    -------
    detlim_extrapolated : np.ndarray
        Extrapolated detection limit curve (in Jy, or in the same unit as the original detection limit) at the original separations.
    """
    shaper = DetlimShaper(r, detlim, stellar_flux, exposure_time)
    if show:
        shaper.plot(
            stellar_flux=new_stellar_flux,
            exposure_time=new_exposure_time
        )
    return shaper.extrapolate(
        stellar_flux=new_stellar_flux,
        exposure_time=new_exposure_time
    )
    
