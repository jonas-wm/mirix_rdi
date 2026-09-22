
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

        # make everyone 1d
        self._logr, self._logdetlim, self._metadata = self._parse(self._logr, self._logdetlim)
        self.a1, self.b1, self.b2 = self.fit_shape()

    @staticmethod
    def _parse(logr: np.ndarray, logdetlim: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:

        # 1. flatten
        input_shape = logr.shape
        logr = logr.flatten()
        logdetlim = logdetlim.flatten()

        # 2. remove nans
        nan_mask = np.isnan(logr) | np.isnan(logdetlim)
        logr = logr[~nan_mask]
        logdetlim = logdetlim[~nan_mask]

        # 3. sort by r
        sort_idx = np.argsort(logr)
        logr = logr[sort_idx]
        logdetlim = logdetlim[sort_idx]

        # 4. store metadata
        metadata = {
            "input_shape": input_shape,
            "nan_mask": nan_mask,
            "sort_idx": sort_idx
        }
        return logr, logdetlim, metadata

    @staticmethod
    def _unparse(logdetlim: np.ndarray, metadata: dict) -> np.ndarray:
        # 1. unsort
        unsort_idx = np.argsort(metadata["sort_idx"])
        logdetlim = logdetlim[unsort_idx]

        # 2. reinsert nans
        nan_mask = metadata["nan_mask"]
        logdetlim_full = np.full(nan_mask.shape, np.nan)
        logdetlim_full[~nan_mask] = logdetlim

        # 3. reshape to original shape
        logdetlim_full = logdetlim_full.reshape(metadata["input_shape"])

        return logdetlim_full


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
        _unparse=True,
        return_shape: bool = False,
        show: bool = False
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
        if not return_shape:
            logdetlim_extrapolated = self._logdetlim + extrapolated_shape - detlim_shape
        else:
            logdetlim_extrapolated = extrapolated_shape

        if _unparse:
            logdetlim_extrapolated = self._unparse(logdetlim_extrapolated, self._metadata)

        if show:
            self.plot(output_stellar_flux=stellar_flux, output_exposure_time=exposure_time)

        return np.exp(logdetlim_extrapolated)


    def plot(self, output_stellar_flux: float, output_exposure_time: float):
        detlim_shape, extrapolated_shape = self.get_extrapolated_shape(
            stellar_flux=output_stellar_flux,
            exposure_time=output_exposure_time
        )

        plt.figure(figsize=(12, 4))
        plt.subplot(1, 3, 1)
        plt.title("Initial Detection Limit Curve")
        plt.plot(np.exp(self._logr), np.exp(self._logdetlim), label="Original", color="gray")
        # plot the shape as well
        
        plt.plot(np.exp(self._logr), np.exp(detlim_shape), label="Fitted Shape", color="darkblue", linestyle="--")
        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("Separation [arcsec]")
        plt.ylabel("Detection Limit [Jy]")
        plt.legend()

        plt.subplot(1, 3, 2)
        plt.title("Shapes")
        plt.plot(np.exp(self._logr), np.exp(detlim_shape), label="Original Shape", color="darkblue", linestyle="--")
        plt.plot(np.exp(self._logr), np.exp(extrapolated_shape), label="Extrapolated Shape", color="red", linestyle="--")
        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("Separation [arcsec]")
        plt.ylabel("Detection Limit [Jy]")
        plt.legend()

        plt.subplot(1, 3, 3)
        plt.title("Extrapolated Detection Limit Curve")
        logdetlim_extrapolated = self._logdetlim + extrapolated_shape - detlim_shape
        plt.plot(np.exp(self._logr), np.exp(logdetlim_extrapolated), label="Extrapolated", color="gray")
        plt.plot(np.exp(self._logr), np.exp(extrapolated_shape), label="Extrapolated Shape", color="red", linestyle="--")
        plt.xscale("log")
        plt.yscale("log")


        plt.show()




def extrapolate_detlim(
    r: np.ndarray,
    detlim: np.ndarray,
    input_stellar_flux: float,
    input_exposure_time: float,
    output_stellar_flux: float = None,
    output_exposure_time: float = None,
    return_shape: bool = False,
    show:bool = False
):
    ds = DetlimShaper(
        r=r,
        detlim=detlim,
        stellar_flux=input_stellar_flux,
        exposure_time=input_exposure_time
    )
    
    return ds.extrapolate(
        stellar_flux=output_stellar_flux,
        exposure_time=output_exposure_time, 
        show=show,
        return_shape=return_shape
    )