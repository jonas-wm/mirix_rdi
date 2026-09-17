class DetlimShaper:

    def __init__(
        self,
        r: np.ndarray,
        detlim: np.ndarray,
        stellar_flux: float,
        exposure_time: float,
    ):
        self.r = r
        self.detlim = detlim
        self.stellar_flux = stellar_flux
        self.exposure_time = exposure_time

        self.a1, self.b1, self.b2 = self.fit_shape()

    def fit_shape(self) -> tuple[float, float, float]:
        from scipy.optimize import curve_fit

        popt, _ = curve_fit(
            self.shaper,
            self.r,
            self.detlim,
            p0=(1.0, 1.0, np.log(np.nanmedian(self.detlim))),
        )

        return popt

    def get_components(
        self,
        stellar_flux: float = None,
        exposure_time: float = None,
    ) -> tuple[np.ndarray, np.ndarray]:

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

        # Speckle-limited component:
        # proportional to stellar flux
        speckle = np.exp(self.b1 - self.a1 * self.r) * flux_ratio

        # Background-limited component:
        # proportional to 1 / sqrt(exposure time)
        background = np.exp(self.b2) * exposure_factor

        return speckle, background

    def extrapolate(
        self,
        stellar_flux: float = None,
        exposure_time: float = None,
    ) -> np.ndarray:

        speckle, background = self.get_components(
            stellar_flux=stellar_flux,
            exposure_time=exposure_time,
        )

        return np.maximum(speckle, background)

    def plot(self):
        plt.figure(figsize=(10, 4))

        # Original fit
        speckle, background = self.get_components()

        plt.plot(
            self.r,
            self.detlim,
            label="Detection Limits",
            color="darkblue",
        )

        plt.plot(
            self.r,
            np.maximum(speckle, background),
            label="Fitted shape",
            color="red",
        )

        plt.plot(
            self.r,
            speckle,
            label="Speckle component",
            color="orange",
            linestyle="--",
        )

        plt.plot(
            self.r,
            background,
            label="Background component",
            color="green",
            linestyle=":",
        )

        # 2x stellar flux
        detlim_twice_flux = self.extrapolate(
            stellar_flux=2 * self.stellar_flux,
        )
        plt.plot(
            self.r,
            detlim_twice_flux,
            label="2x stellar flux",
            linestyle="--",
        )

        # 2x exposure time
        detlim_twice_exptime = self.extrapolate(
            exposure_time=2 * self.exposure_time,
        )
        plt.plot(
            self.r,
            detlim_twice_exptime,
            label="2x exposure time",
            linestyle=":",
        )

        plt.yscale("log")
        plt.xlabel("Separation [arcsec]")
        plt.ylabel("Detection limit [Flux]")
        plt.legend()
        plt.show()

    @staticmethod
    def shaper(
        r: np.ndarray,
        a1: float,
        b1: float,
        b2: float,
    ) -> np.ndarray:
        return np.exp(np.maximum(b1 - a1 * r, b2))rrrrf