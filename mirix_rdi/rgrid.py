

import numpy as np
from typing import Literal

from .conversion_utils import arcsec2rad, rad2arcsec
import matplotlib.pyplot as plt
from oakley import *
from matplotlib.colors import LogNorm, SymLogNorm, Normalize as Norm
from matplotlib.animation import FuncAnimation

    
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
import astropy.units as u



# ----------------------- #
# !-- Custom Colormap --! #
# ----------------------- #

from matplotlib.colors import ListedColormap
from matplotlib.colors import LinearSegmentedColormap

cmap_high_default = LinearSegmentedColormap.from_list(
    "cmap_high_default",
    ["orange", "red"],
)

def _make_snr_cmap(
    cmap_low="viridis",
    cmap_high=cmap_high_default,
    threshold = 0.75,
):
    """
    Creates a colomap with a sudden discontinuity at a given threshold.
    """
    n_low = int(round(256 * threshold))
    n_high = 256 - n_low

    colors = np.vstack([
        plt.get_cmap(cmap_low)(np.linspace(0, 1, n_low)),
        plt.get_cmap(cmap_high)(np.linspace(0, 1, n_high))
    ])
    name = f"snr[{threshold:.2f}]"
    return ListedColormap(colors, name=name)

class SNRNorm(Norm):
    """
    A normalization for the SNR colormap, which maps the value of the discontinuity to the threshold of the colormap.
    """
    def __init__(self, vmin, vmax, threshold=5, normalized_threshold=0.75, clip=False):
        super().__init__(vmin=vmin, vmax=vmax, clip=clip)
        self.norm_below = Norm(vmin=vmin, vmax=threshold, clip=clip)
        self.norm_above = Norm(vmin=threshold, vmax=vmax, clip=clip)
        self.threshold = threshold
        self.nthreshold = normalized_threshold

    def __call__(self, value, clip=None):
        value, is_scalar = self.process_value(value)
        x = value.data
        y = np.empty_like(x, dtype=np.float64)

        below = x <= self.norm_below.vmax
        y[below] = self.norm_below(x[below]) * self.nthreshold
        y[~below] = self.norm_above(x[~below]) * (1-self.nthreshold) + self.nthreshold

        return y if not is_scalar else y.item()

    def inverse(self, value):
        y = np.asarray(value)
        below = value <= self.nthreshold
        x = np.empty_like(y, dtype=np.float64)

        x[below] = self.norm_below.inverse(y[below] / self.nthreshold)
        x[~below] = self.norm_above.inverse((y[~below] - self.nthreshold) / (1-self.nthreshold))

        return x

def _get_cmap_and_norm_for_snr(cmap_name:str, vmin:float, vmax:float):
    """
    Parameters
    ----------
    cmap_name : str
        Expected "snr[5,0.75]" or snr[10,0.5]". The first number corresponds to the locaction
        of the discontinuity in the colormap, and the second number corresponds to the normalized
        value of the discontinuity in the colormap.
    vmin : float
        Minimum value for the colormap.
    vmax : float
        Maximum value for the colormap.
    
    Returns
    -------
    cmap : str
        The colormap name to use for the plot.
    norm : SNRNorm
        The normalization to use for the plot.
    """
    # Extract the normalized threshold from the colormap name
    assert cmap_name.startswith("snr"), "Colormap name must start with 'snr'."
    assert cmap_name[3] == "[", "Colormap name must be of the form 'snr[threshold,normalized_threshold]'."
    assert cmap_name[-1] == "]", "Colormap name must be of the form 'snr[threshold,normalized_threshold]'."
    threshold, normalized_threshold = map(float, cmap_name[4:-1].split(','))
    assert 0 < normalized_threshold < 1, "Normalized threshold must be between 0 and 1."

    # remove the treshold from the colormap name
    cmap_name = f"snr[{normalized_threshold:.2f}]"
    return _make_snr_cmap(threshold=normalized_threshold), SNRNorm(vmin=vmin, vmax=vmax, threshold=threshold, normalized_threshold=normalized_threshold)




# ------------------ #
# !-- Grid utils --! #
# ------------------ #

class RGrid:
    """
    A simple class to contain utility functions for working with the physical
    grid of an image.
    """
    pixel2arcsec_scale = 0.11

    def __init__(
        self,
        Nx:int,
        dx:float,
        Ny:int = None,
        dy:float = None,
        unit:Literal['arcsec', 'pixel', 'rad', 'au'] = 'arcsec',
        distance_pc:float = None,
        pixel2arcsec:float = pixel2arcsec_scale
    ):
        """
        Physical sampling of the image, with coordinates
        centered on the center of the image.

        Parameters
        ----------
        Nx : int
            Number of pixels in the x direction.
        dx : float
            Pixel scale in the x direction, in the specified unit.
        Ny : int, optional
            Number of pixels in the y direction. If None, set to Nx, by default None.
        dy : float, optional
            Pixel scale in the y direction, in the specified unit. If None, set to dx, by default None.
        unit : Literal['arcsec', 'pixel', 'rad', 'au'], optional
            Unit of the pixel scale, by default 'arcsec'.
        distance_pc : float, optional
            Distance to the object in parsecs. If None, not used, by default None.
        """
        self.Nx = Nx
        self.dx = dx
        self.Ny = Ny if Ny is not None else Nx
        self.dy = dy if dy is not None else dx
        self.unit = unit
        self.distance_pc = distance_pc
        self.pixel2arcsec_scale = pixel2arcsec

    @staticmethod
    def from_image(
        image_array2d: np.ndarray|tuple|int,
        distance_pc:float = None,
        pixel2arcsec:float = 0.11
    ):
        """
        Returns an RGrid object with the same shape as the input image, and a pixel scale of 1 in the specified unit.

        Parameters
        ----------
        image_array2d : np.ndarray|tuple|int
            The image to which the grid should be initialized. Can be a 2D array (or more, last two dimensions will be the spatial one), a tuple of (Ny, Nx), or an integer (for square images).
        distance_pc : float, optional
            Necessary to convert from arcsec to au, by default None.
        
        Notes
        -----
        The grid is initialized in arseconds by default.
        Use `to_pixel`, `to_arcsec`, `to_au` or `to_rad` to convert to the desired unit.
        """
        if isinstance(image_array2d, np.ndarray):
            assert image_array2d.ndim >= 2, "Input image must be at least a 2D array."
            Ny, Nx = image_array2d.shape[-2:]
        elif isinstance(image_array2d, tuple):
            assert len(image_array2d) == 2, "Input tuple must be of the form (Ny, Nx)."
            Ny, Nx = image_array2d
        elif isinstance(image_array2d, int):
            Nx = Ny = image_array2d
        else:
            raise ValueError("Invalid input for image_array2d. Must be a 2D array, a tuple of (Ny, Nx), or an integer.")
        dx = pixel2arcsec
        return RGrid(Nx, dx, Ny, dx, unit='arcsec', distance_pc=distance_pc, pixel2arcsec=pixel2arcsec)

    def __repr__(self):
        return f"<RGrid(Nx={self.Nx}, dx={self.dx:.3g}, Ny={self.Ny}, dy={self.dy:.3g}, unit={self.unit})>"
        

    def __eq__(self, other):
        """
        Checks equality between two grids by comapring their parameters.
        Doesn't check types nore units.
        """
        try:
            return (
                self.Nx == other.Nx and
                self.dx == other.dx and
                self.Ny == other.Ny and
                self.dy == other.dy
            )
        except AttributeError:
            return False
    
    @property
    def shape(self):
        """
        Returns the shape of the grid as a tuple (Ny, Nx).
        """
        return (self.Ny, self.Nx)
    
    # ------------------- #
    # !-- Coordinates --! #
    # ------------------- #
    
    @property
    def x(self):
        """
        Returns the x coordinates of the grid, centered on the center of the image.
        """
        if hasattr(self, '_x'):
            return self._x
        self._x = (np.arange(self.Nx) - (self.Nx-1) / 2) * self.dx
        return self.x

    @property
    def y(self):
        """
        Returns the y coordinates of the grid, centered on the center of the image.
        """
        if hasattr(self, '_y'):
            return self._y
        self._y = (np.arange(self.Ny) - (self.Ny-1) / 2) * self.dy
        return self.y
    
    @property
    def xx(self):
        """
        Returns the 2D x coordinates of the grid, centered on the center of the image.
        """
        if hasattr(self, '_xx'):
            return self._xx
        self._xx = np.tile(self.x[np.newaxis, :], (self.Ny, 1))
        return self.xx
    
    @property
    def yy(self):
        """
        Returns the 2D y coordinates of the grid, centered on the center of the image.
        """
        if hasattr(self, '_yy'):
            return self._yy
        self._yy = np.tile(self.y[:, np.newaxis], (1, self.Nx))
        return self.yy
    
    @property
    def rr(self):
        """
        Returns the 2D radial coordinates of the grid, centered on the center of the image.
        """
        if hasattr(self, '_rr'):
            return self._rr
        self._rr = np.sqrt(self.xx**2 + self.yy**2)
        return self.rr
    
    @property
    def tt(self):
        """
        Returns the azimutal angle of the grid, in radians.
        """
        if hasattr(self, '_tt'):
            return self._tt
        self._tt = np.arctan2(self.yy, self.xx)
        return self.tt
    


    # ------------------- #
    # !-- Conversions --! #
    # ------------------- #

    def to_au(self) -> 'RGrid':
        """
        Converts the grid to astronomical units. Requires
        distance_pc to be set.
        """

        # 1. Check wether we need distance
        if self.unit == "au":
            return RGrid(self.Nx, self.dx, self.Ny, self.dy, unit='au', distance_pc=self.distance_pc)
        assert self.distance_pc is not None, "Distance to the object must be set to convert to au."

        # 2. Convert to arcsec
        rgrid_arcsec = self.to_arcsec()

        # 3. Convert to au
        return RGrid(
            self.Nx,
            rgrid_arcsec.dx * self.distance_pc,
            self.Ny,
            rgrid_arcsec.dy * self.distance_pc,
            unit='au',
            distance_pc=self.distance_pc
        )
    
    def to_arcsec(self) -> 'RGrid':
        """
        Converts the grid to arcseconds.
        """
        if self.unit == "arcsec":
            return RGrid(self.Nx, self.dx, self.Ny, self.dy, unit='arcsec', distance_pc=self.distance_pc)
        elif self.unit == "pixel":
            return RGrid(self.Nx, self.dx * self.pixel2arcsec_scale, self.Ny, self.dy * self.pixel2arcsec_scale, unit='arcsec', distance_pc=self.distance_pc)
        elif self.unit == "au":
            assert self.distance_pc is not None, "Distance to the object must be set to convert from au."
            return RGrid(self.Nx, self.dx / self.distance_pc, self.Ny, self.dy / self.distance_pc, unit='arcsec', distance_pc=self.distance_pc)
        elif self.unit == "rad":
            return RGrid(self.Nx, rad2arcsec(self.dx), self.Ny, rad2arcsec(self.dy), unit='arcsec', distance_pc=self.distance_pc)
        else:
            raise ValueError(f"Unknown unit {self.unit}.")
    
    def to_rad(self) -> 'RGrid':
        """
        Converts the grid to radians.
        """
        if self.unit == "rad":
            return RGrid(self.Nx, self.dx, self.Ny, self.dy, unit='rad', distance_pc=self.distance_pc)
        grid_arcsec = self.to_arcsec()
        return RGrid(self.Nx, arcsec2rad(grid_arcsec.dx), self.Ny, arcsec2rad(grid_arcsec.dy), unit='rad', distance_pc=self.distance_pc)

    def to_pixel(self) -> 'RGrid':
        """
        Converts the grid to pixels.
        """
        if self.unit == "pixel":
            return RGrid(self.Nx, self.dx, self.Ny, self.dy, unit='pixel', distance_pc=self.distance_pc)
        grid_arcsec = self.to_arcsec()
        return RGrid(self.Nx, grid_arcsec.dx / self.pixel2arcsec_scale, self.Ny, grid_arcsec.dy / self.pixel2arcsec_scale, unit='pixel', distance_pc=self.distance_pc)
    
    def cropped_to(
        self,
        image_array2d: np.ndarray | tuple | int,
    ) -> 'RGrid':
        """
        Returns a new RGrid cropped to the size of the input image.

        Parameters
        ----------
        image_array2d : np.ndarray | tuple | int
            The image to which the grid should be cropped. Can be a 2D array (or more, last two dimensions will be the spatial one), a tuple of (Ny, Nx), or an integer (for square images).
        """
        if isinstance(image_array2d, np.ndarray):
            assert image_array2d.ndim >= 2, "Input image must be at least a 2D array."
            Ny, Nx = image_array2d.shape[-2:]
        elif isinstance(image_array2d, tuple):
            assert len(image_array2d) == 2, "Input tuple must be of the form (Ny, Nx)."
            Ny, Nx = image_array2d
        elif isinstance(image_array2d, int):
            Nx = Ny = image_array2d
        else:
            raise ValueError("Invalid input for image_array2d. Must be a 2D array, a tuple of (Ny, Nx), or an integer.")
        return RGrid(Nx, self.dx, Ny, self.dy, unit=self.unit, distance_pc=self.distance_pc)
  

    def zeros(self) -> np.ndarray:
        """
        Returns a 2D array of zeros with the same shape as the grid.
        """
        return np.zeros(self.shape)
    
    def ones(self) -> np.ndarray:
        """
        Returns a 2D array of ones with the same shape as the grid.
        """
        return np.ones(self.shape)
    
    def mask(
        self,
        r_min:float = None,
        r_max:float = None,
        t_min:float = None,
        t_max:float = None,
        x_min:float = None,
        x_max:float = None,
        y_min:float = None,
        y_max:float = None,
        x_offset:float = 0,
        y_offset:float = 0
    ):
        """
        Returns a boolean mask of the grid, with True values where the conditions on `r, t, x, y` are satisfied.
        All `r, t, x, y` are in the unit of the grid.
        
        Parameters
        ----------
        r_min : float, optional
            Minimum radial distance, by default None (no minimum).
        r_max : float, optional
            Maximum radial distance, by default None (no maximum).
        t_min : float, optional
            Minimum azimutal angle, by default None (no minimum).
        t_max : float, optional
            Maximum azimutal angle, by default None (no maximum).
        x_min : float, optional
            Minimum x coordinate, by default None (no minimum).
        x_max : float, optional
            Maximum x coordinate, by default None (no maximum).
        y_min : float, optional
            Minimum y coordinate, by default None (no minimum).
        y_max : float, optional
            Maximum y coordinate, by default None (no maximum).
        x_offset : float, optional
            Offset to apply to the x coordinates, by default 0.
        y_offset : float, optional
            Offset to apply to the y coordinates, by default 0.
        
        Notes
        -----
        Inequalities are strict on the lower bound and non strict on the upper
        bound.
        The angle theta should be in (-pi, pi], as these are the values
        returns by `atan2`.
        """
        # Apply offsets to the coordinates
        xx = self.xx - x_offset
        yy = self.yy - y_offset
        rr = np.sqrt(xx**2 + yy**2)
        tt = np.arctan2(yy, xx)

        mask = self.ones().astype(bool)
        if r_min is not None:
            mask = mask & (rr >= r_min)
        if r_max is not None:
            mask = mask & (rr < r_max)
        if t_min is not None:
            mask = mask & (tt >= t_min)
        if t_max is not None:
            mask = mask & (tt < t_max)
        if x_min is not None:
            mask = mask & (xx >= x_min)
        if x_max is not None:
            mask = mask & (xx < x_max)
        if y_min is not None:
            mask = mask & (yy >= y_min)
        if y_max is not None:
            mask = mask & (yy < y_max)
        return mask

    def mask_list(
        self,
        radial_bins:list[float] = [0, np.inf]
    ) -> list[np.ndarray]:
        """
        Parameters
        ----------
        radial_bins : list[float], optional
            List of radial bin edges, by default [0, np.inf].
        
        Returns 
        -------
        list[np.ndarray]
            List of boolean masks corresponding to the radial bins.
        """
        return [self.mask(r_min=r_min, r_max=r_max) for r_min, r_max in zip(radial_bins[:-1], radial_bins[1:])]
        

    def indices(self, x, y) -> tuple[int, int]:
        """
        Returns the pixel indices corresponding to the input coordinates
        (x, y) in the unit of the grid. Returns (ix, iy) as integers.

        Returns
        -------
        tuple[int, int]
            Pixel indices (ix, iy) corresponding to the input coordinates (x, y).
        """
        return np.unravel_index(np.argmin((self.xx - x)**2 + (self.yy - y)**2), self.shape)[::-1] # from y,x to x,y indexing
    

    # ------------- #
    # !-- Plots --! #
    # ------------- #

    def plot(
        self,
        image:np.ndarray,
        qmin:float = None,
        qmax:float = None,
        vmin:float = None,
        vmax:float = None,
        log_scale:bool = None,
        symlog_threshold:float = None,
        colorbar_label:str = None,
        colormap:Literal[
            'viridis', 'plasma', 'inferno', 'magma', 'cividis', # perceptually uniform
            'hsv', # cyclic (for phase maps for instance)
            'bwr', # blue red diverging (for difference maps for instance)
            'rainbow', 'jet', 'turbo', 'nipy_spectral', # non uniform, not recommended
            "snr[5,0.75]", "snr[10,0.8]", "snr[3,0.5]" # custom SNR colormaps with discontinuity (put any two numbers you want)
        ] = 'cividis',
        alpha:float = 1.0,
        colorbar_shrink:float = 1.0,
        colorbar_pad:float = 0.02,
        symmetric_colorbar:bool = False,
        circle_inner:float = None,
        circle_outer:float = None,
        fqpm_width:float = None,
        fqpm_angle:float = -4.835,
        lw:float = 1.5,
        metadata:dict = {}
    ):
        """
        Plots on the current ax the value of the input array
        as a colormesh.

        Parameters
        ----------
        image: np.ndarray 
            The image to plot. 2D array of shape (Ny, Nx), real.
        qmin: float, optional
            Minimum quantile to use for setting the colorbar range. Only used if vmin is not set. If qmax is not set, it will be set to 1 - qmin.
            Defaults to 0.001 if both qmin and qmax are not set.
        qmax: float, optional
            Maximum quantile to use for setting the colorbar range. Only used if vmax is not set. If qmin is not set, it will be set to 1 - qmax.
            Defaults to None.
        vmin: float, optional
            Minimum value to use for the colorbar. If not set, it will be set based on the qmin quantile.
            Defaults to None.
        vmax: float, optional
            Maximum value to use for the colorbar. If not set, it will be set based on the qmax quantile.
            Defaults to None.
        log_scale: bool, optional
            Whether to use a logarithmic scale for the colorbar. If not set, it will be set to True if the ratio between vmax and vmin is greater than 1e3,
            and False otherwise.
            Defaults to None.
        symlog_threshold: float, optional
            Threshold for the symmetric logarithmic scale. Only used if log_scale is True.
            Defaults to None (no symlog).
        colorbar_label: str, optional
            Label to use for the colorbar. If not set, no colorbar will be displayed.
            Defaults to None.
        colormap: str, optional
            Colormap to use for the plot. Defaults to 'cividis'. Use 'hsv' for phase maps. Use 'bwr' for difference maps.
        alpha: float, optional
            Alpha value for the colormap. Defaults to 1.0 (no transparency).
        colorbar_shrink: float, optional
            Shrink factor for the colorbar. Defaults to 1.0 (no shrink).
        colorbar_pad: float, optional
            Padding between the colorbar and the plot. Defaults to 0.02.
        circle_outer: float, optional
            If set, draws a circle of the specified radius on the plot and hides the rest of the image.
            In the same units as the grid.
        circle_inner: float, optional
            If set, draws a circle of the specified radius on the plot and hides the rest of the image.
            In the same units as the grid.
        fqpm_width: float, optional
            If set, draws a FQPM pattern on the plot with the specified width. The width is in the same units as the grid.
        fqpm_angle: float, optional
            Rotates the FQPM pattern by the specified angle in degrees.
            Defaults to -4.835 degrees, which is the angle of the FQPM for JWST MIRI. 
        lw: float, optional
            Line width for the FQPM pattern and the circles. Defaults to 1.5.
        metadata: dict, optional
            The provided dictionnary will be modified in place to add arguments
            to pass for an identical plot. For instance, if vmin and vmax are set automatically,
            they will be added to the metadata dict, so that the user can reproduce the same plot later,
            with: `plot_image2d(image, **metadata)`.
        """
        if image.ndim > 2:
            # squeeze extra dimensions, if any
            image = np.squeeze(image)
        # whenever np.inf replace by np.nan
        image = np.where(np.isinf(image), np.nan, image)

        # 1. Handle parameters
        assert isinstance(image, np.ndarray), "Image must be a numpy array"
        assert image.ndim == 2, "Image must be a 2D array"
        #assert image.shape == self.shape, f"Image shape {image.shape} does not match grid shape {self.shape}"
        if self.shape != image.shape:
            from .fft_utils import crop_to
            # crop self to image shape, or crop image to self shape
            min_shape = (min(self.shape[0], image.shape[0]), min(self.shape[1], image.shape[1]))
            image = crop_to(image, min_shape)
            self = self.cropped_to(min_shape)

        Z = image
        # hide values outside for bounds definitions
        if circle_outer is not None or circle_inner is not None:
            mask = self.mask(r_min=circle_inner, r_max=circle_outer)
            Z = np.where(mask, image, np.nan)

        # if qmin is set but not qmax, assume symmetric quantiles
        if qmin is None:
            if qmax is not None:
                qmin = 1 - qmax
            else:
                qmin = 0.001
        if qmin is not None and qmax is None:
            qmax = 1 - qmin
        if symmetric_colorbar and vmin is None and vmax is not None:
            vmin = -vmax
        if symmetric_colorbar and vmax is None and vmin is not None:
            vmax = -vmin
            
            
        # set colorbar range
        vmin = np.nanquantile(Z, qmin) if vmin is None else vmin
        vmax = np.nanquantile(Z, qmax) if vmax is None else vmax
        if symmetric_colorbar:
            vmin = -max(abs(vmin), abs(vmax))
            vmax = max(abs(vmin), abs(vmax))

        if log_scale:
            Z_pos = Z[Z > 0]
            if len(Z_pos) == 0:
                Message("No positive values in the image, cannot use log scale. Switching to linear scale.", "?")
                log_scale = False
                
        # decide on log scale
        if log_scale is None:
            if vmin <= 0:
                log_scale = False
            elif vmax / vmin > 1e3:
                log_scale = True
            else:
                log_scale = False
        if log_scale:
            assert symlog_threshold is not None or vmin > 0, "Log scale requires either a symlog threshold or a positive vmin."

        # update vmin and vmax if too close to machine precision
        if vmin != 0:
            if np.abs(vmin - vmax) / np.abs(vmin) < 1e-5:
                vmin = vmax / 1.1
                vmax = vmax * 1.1

        metadata.update({
            "qmin": qmin,
            "qmax": qmax,
            "vmin": vmin,
            "vmax": vmax,
            "log_scale": log_scale,
            "symlog_threshold": symlog_threshold,
            "colorbar_label": colorbar_label,
            "colormap": colormap,
            "colorbar_shrink": colorbar_shrink,
            "colorbar_pad": colorbar_pad,
            "symmetric_colorbar": symmetric_colorbar,
            "circle_inner": circle_inner,
            "circle_outer": circle_outer,
            "fqpm_width": fqpm_width,
            "fqpm_angle": fqpm_angle,
            "lw": lw,
        })
                
        
        Z = image

        if colormap.startswith("snr"):
            log_scale=False # only linear scale is accepted here
            colormap, norm = _get_cmap_and_norm_for_snr(colormap, vmin=vmin, vmax=vmax)
        else:
            if symlog_threshold is not None and log_scale:
                norm = SymLogNorm(linthresh=symlog_threshold, vmin=vmin, vmax=vmax)
            elif log_scale:
                norm = LogNorm(vmin=vmin, vmax=vmax)
            else:
                norm = Norm(vmin=vmin, vmax=vmax)

        mesh = plt.pcolormesh(
            self.x, self.y, Z, shading='auto',
            cmap=colormap, norm=norm, alpha=alpha
        )
        
        if colorbar_label is not None:
            plt.colorbar(label=colorbar_label, shrink=colorbar_shrink, pad=colorbar_pad)


        # --------------------- #
        # !-- Fancy Patches --! #
        # --------------------- #

        xmin, xmax = plt.xlim()
        ymin, ymax = plt.ylim()
        plt.xlim(xmin, xmax)
        plt.ylim(ymin, ymax)

        from matplotlib.patches import Circle, Rectangle, Wedge
        circle_outer_patch, circle_outer_patch_edge = None, None
        circle_inner_patch_face, circle_inner_patch_edge = None, None
        rectangle_1_face, rectangle_2_face, rectangle_1_edge, rectangle_2_edge = None, None, None, None
        doughnut = None
        ax = plt.gca()

        if circle_outer is not None:
            # Draw black circle contour
            circle_outer_patch = Circle(
                (0, 0), circle_outer, fill=False,
                edgecolor='black', linewidth=lw,
            )
            ax.add_patch(circle_outer_patch)
            mesh.set_clip_path(circle_outer_patch) # hide heatmap outside the circle

            # Set limits accordingly
            outer_circle = 1.22 * circle_outer
            ax.set_xlim(max(-outer_circle, xmin), min(outer_circle, xmax))
            ax.set_ylim(max(-outer_circle, ymin), min(outer_circle, ymax))

            # Hide top and right spines if the circle is fully visible
            if xmax >= outer_circle / 1.22 and ymax >= outer_circle / 1.22:
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
            
        if circle_inner is not None:
            # Draw black circle contour
            circle_inner_patch_face = Circle(
                (0, 0), circle_inner, fill=True,
                facecolor='white', edgecolor='none',
                linewidth=lw,
            )
            circle_inner_patch_edge = Circle(
                (0, 0), circle_inner, fill=True,
                facecolor='none', edgecolor='black',
                linewidth=lw * 2,
            )

        if fqpm_width is not None:
            if circle_outer is None:
                circle_outer = max(np.abs(xmax - xmin), np.abs(ymax - ymin))

            rectangle_width = circle_outer * 2.2
            rectangle_height = fqpm_width
            
            rectangle_1_edge = Rectangle(
                (-rectangle_width / 2, -rectangle_height / 2), rectangle_width, rectangle_height,
                facecolor="none", edgecolor="black",
                angle = fqpm_angle, rotation_point="center",
                linewidth=lw * 2
            )
            rectangle_1_face = Rectangle(
                (-rectangle_width / 2, -rectangle_height / 2), rectangle_width, rectangle_height,
                facecolor="white", edgecolor="none",
                angle = fqpm_angle, rotation_point="center",
                linewidth=lw
            )

            rectangle_2_edge = Rectangle(
                (-rectangle_width / 2, -rectangle_height / 2), rectangle_width, rectangle_height,
                facecolor="none", edgecolor="black",
                angle = fqpm_angle + 90, rotation_point="center",
                linewidth=lw * 2,
            )
            rectangle_2_face = Rectangle(
                (-rectangle_width / 2, -rectangle_height / 2), rectangle_width, rectangle_height,
                facecolor="white", edgecolor="none",
                angle = fqpm_angle + 90, rotation_point="center",
                linewidth=lw
            )

            doughnut = Wedge(
                (0, 0), 2 * circle_outer, 0, 360, width=circle_outer,
                facecolor="white", edgecolor="none"
            )

            circle_outer_patch_edge = Circle(
                (0, 0), circle_outer, fill=False,
                edgecolor='black', facecolor='none',
                linewidth=lw * 2,
            )

        for patch in [
            circle_outer_patch, circle_outer_patch_edge, circle_inner_patch_edge,
            rectangle_1_edge, rectangle_2_edge, rectangle_1_face, rectangle_2_face,
            circle_inner_patch_face, doughnut
        ]:
            if patch is not None:
                ax.add_patch(patch)
            
        plt.xlabel(f"x [{self.unit}]")
        plt.ylabel(f"y [{self.unit}]")
        plt.gca().set_aspect('equal', adjustable='box')



    @staticmethod
    def plot_north_east(
        wcs: WCS | float = 0,
        color="black",
        relative_arrow_size:float = 0.1,
        relative_text_margin:float = 0.15
    ):
        """
        Assumes a plot created with `plot_image2d` and adds north/east arrows to it.

        Parameters
        ----------
        wcs : WCS
            WCS object corresponding to the image. Create using `WCS(hdul[1].header)`.
            If float, assumes it to be an angle in radians, with 0 rad meaning north is up.
        color : str, optional
            Color of the arrows and text, by default "black".
        relative_arrow_size : float, optional
            Size of the arrows relative to the minimum axis size, by default 0.1.
        relative_text_margin : float, optional
            Margin from the tip of the arrows to place the text, by default 0.15.
        """
        ax = plt.gca()

        if isinstance(wcs, WCS):
            # Choose a reference pixel near where you draw the arrows
            x0, y0 = 50, 50  # arbitrary, just avoid edges

            # Convert to sky coordinates
            sky0 = SkyCoord.from_pixel(x0, y0, wcs)

            # Small offset on the sky
            delta = 1 * u.arcsec

            sky_north = sky0.directional_offset_by(0 * u.deg, delta)
            sky_east  = sky0.directional_offset_by(90 * u.deg, delta)

            # Back to pixel coordinates
            xN, yN = sky_north.to_pixel(wcs)
            xE, yE = sky_east.to_pixel(wcs)

            # Direction vectors in pixel space
            north_vec = np.array([xN - x0, yN - y0])
            east_vec  = np.array([xE - x0, yE - y0])

        elif wcs is None:
            wcs = 0
        else:
            # assume its an angle in radians
            north_vec = np.array([-np.sin(wcs), np.cos(wcs)])
            east_vec  = - np.array([np.cos(wcs), np.sin(wcs)]) # since east is actually left and not right

        # Normalize and scale
        min_axis = min(np.diff(ax.get_xlim()), np.diff(ax.get_ylim()))[0]
        L = min_axis * relative_arrow_size

        north_vec = north_vec / np.linalg.norm(north_vec) * L
        east_vec  = east_vec  / np.linalg.norm(east_vec)  * L


        # Origin (top-left-ish)
        x_min, x_max = ax.get_xlim()
        y_min, y_max = ax.get_ylim()
        relative_margin = (1+relative_text_margin)*relative_arrow_size*1.3 / np.sqrt(2)
        cx = x_min + relative_margin * (x_max - x_min)
        cy = y_max - relative_margin * (y_max - y_min)
        ox = cx - 0.5 * (east_vec[0] + north_vec[0])
        oy = cy - 0.5 * (east_vec[1] + north_vec[1])

        ax.quiver(ox, oy, east_vec[0], east_vec[1],
                angles='xy', scale_units='xy', scale=1, color=color)
        ax.quiver(ox, oy, north_vec[0], north_vec[1],
                angles='xy', scale_units='xy', scale=1, color=color)
        
        text_offset = (1 + relative_text_margin)

        ax.text(ox + east_vec[0]*text_offset, oy + east_vec[1]*text_offset, 'E',
                ha='center', va='center', fontweight='bold', color=color)
        ax.text(ox + north_vec[0]*text_offset, oy + north_vec[1]*text_offset, 'N',
                ha='center', va='center', fontweight='bold', color=color)

        
    @staticmethod
    def plot_radial_profile(
        r_array: np.ndarray, profile_array: np.ndarray,
        contrast_scale: float = None, distance_pc: float = None,
    **kwargs):
        """
        Plots a radial profile. Uses plt.<method>, therefore it uses the current subplot.
        
        Parameters
        ----------
        r_array : np.ndarray
            1D array representing the radial distances. Expected to be in arcseconds.
        profile_array : np.ndarray
            1D array representing the profile values at each radial distance. Are expected to be in Jy.
        contrast_scale : float, optional
            If provided, adds a twin y axis in contrast scale, by default None. Put the flux of the star here, in the same units 
            as the profile array (probably Jy).
        distance_pc : float, optional
            If provided, adds a twin x axis in au scale, by default None. Put the distance to the object here, in parsecs.
        """
        plt.plot(r_array, np.abs(profile_array), **kwargs)
        plt.ylabel("Flux [Jy]")
        plt.xlabel("Separation [arcsec]")
        plt.yscale("log")
        plt.grid(which='both', ls='--', alpha=0.5)
        plt.xlim(left=0)

        if contrast_scale is not None:
            ax1 = plt.gca()

            # thank you gemini <3
            def forward(x):
                return x / contrast_scale
            def backward(x):
                return x * contrast_scale
            
            ax2 = ax1.secondary_yaxis('right', functions=(forward, backward))
            ax2.set_yscale("log")
            ax2.set_ylabel("Contrast")
            plt.sca(ax1)  # set back the current axis to the original one, in case the user wants to plot something else on it after

        if distance_pc is not None:
            ax1 = plt.gca()

            def forward(x):
                return x * distance_pc
            def backward(x):
                return x / distance_pc
            
            ax3 = ax1.secondary_xaxis('top', functions=(forward, backward))
            ax3.set_xlabel("Separation [au]")
            plt.sca(ax1)  # set back the current axis to the original one, in case the user wants to plot something else on it after
            #pos = ax1.get_position()
            #ax1.set_position([pos.x0, pos.y0, pos.width, pos.height*0.8])

    def make_gif(
        self,

        # 1. Data
        image_sequence:list[np.ndarray],

        # 2. GIF parameters
        fig:plt.Figure,
        filename:str = 'animation.gif',
        frame_to_title:callable = lambda i: f"Frame n°{i}",
        fps:int = 10,

        # 3. Plot parameters (as in `plot_image2d`)
        qmin:float = 0.001,
        qmax:float = None,
        vmin:float = None,
        vmax:float = None,
        log_scale:bool = None,
        pixel2arcsec: float = 0.11,
        colorbar_label:str = 'Flux [Jy/pixel]',
        symetric_colorbar:bool = False,
        colormap:Literal['viridis', 'plasma', 'inferno', 'magma', 'cividis', 'bwr', 'hsv'] = 'cividis'
    ):
        """
        Creates and saves a GIF from a sequence of 2D images.
        
        Parameters
        ----------
        image_sequence : list[np.ndarray]
            List of 2D arrays representing the images.
        fig : plt.Figure
            Matplotlib figure to use for the animation.
        filename : str, optional
            Filename to save the GIF, by default 'animation.gif'.
        frame_to_title : callable[[int], str], optional
            Function that takes the frame index and returns the title for that frame, by default a function that returns "Frame n°{i}".
        fps : int, optional
            Frames per second for the GIF, by default 10.
        
        Notes
        -----
        Other plotting parameters are the same as for `plot_image2d`.
        """
    
        
        with Message(f"Preparing animation for {cstr(image_sequence.shape[0]):c} frames..."):
            # 1. Initialize the figure
            ax = fig.gca()

            X, Y = self.xx, self.yy
            Z = image_sequence

            # if qmin is set but not qmax, assume symmetric quantiles
            qmax = (1 - qmin) if qmax is None else qmax
            
            vmin = np.nanquantile(Z, qmin) if vmin is None else vmin
            vmax = np.nanquantile(Z, qmax) if vmax is None else vmax

            if symetric_colorbar:
                abs_max = max(abs(vmin), abs(vmax))
                vmin, vmax = -abs_max, abs_max
            
            if log_scale is None:
                # if there is data below 0, no logscale
                if vmin <= 0:
                    log_scale = False
                    
                # if max value is far far greater than min value, logscale
                elif vmax / vmin > 1e3:
                    log_scale = True
                else:
                    log_scale = False
            else:
                vmin = np.abs(vmin) if log_scale else vmin
                vmax = np.abs(vmax) if log_scale else vmax
            
            Z = image_sequence[0]
            # 4. Plot the mesh and kep it for the animation
            if log_scale:
                mesh = ax.pcolormesh(
                    X, Y, Z, shading='auto', cmap=colormap, 
                    norm = LogNorm(vmin=vmin, vmax=vmax, clip=True)
                )
            else:
                mesh = ax.pcolormesh(
                    X, Y, Z, shading='auto', cmap=colormap, 
                    vmin=vmin, vmax=vmax
                )
            Message.print(f"Log scale set to: {cstr(log_scale):c}")
            
            # 5. Set the axis labels and colorbar
            ax.set_xlabel(f"x [{self.unit}]")
            ax.set_ylabel(f"y [{self.unit}]")
            ax.set_aspect('equal', adjustable='box')
            fig.colorbar(mesh, ax=ax, label=colorbar_label)  
            
            # 6. Set title and keep it for the animation  
            title = ax.set_title(frame_to_title(0))
            
            # 7. Animation function
            def animate(i):
                Z = image_sequence[i]
                mesh.set_array(Z.ravel())
                title.set_text(frame_to_title(i))
                return mesh, title # return updated artists for blitting
            
            # 8. Create the animation
            anim = FuncAnimation(fig, animate, frames=len(image_sequence), interval=200, blit=True)
            Message("Animation ready!", "#")
        
            # 9. Save as gif
            with Task("Saving GIF..."):
                anim.save(filename, writer='pillow', fps=fps)
            
            Message(f"GIF saved to {cstr(filename):g}", "#")
            plt.close()
        
        


# ------------------ #
# !-- Plot utils --! #
# ------------------ #

def plot_image2d(
    image:np.ndarray,
    qmin:float = None,
    qmax:float = None,
    vmin:float = None,
    vmax:float = None,
    log_scale:bool = None,
    symlog_threshold:float = None,
    colorbar_label:str = 'Flux [Jy/pixel]',
    colormap:Literal[
        'viridis', 'plasma', 'inferno', 'magma', 'cividis', # perceptually uniform
        'hsv', # cyclic (for phase maps for instance)
        'bwr', # blue red diverging (for difference maps for instance)
        'rainbow', 'jet', 'turbo', 'nipy_spectral', # non uniform, not recommended
        "snr[5,0.75]", "snr[10,0.8]", "snr[3,0.5]" # custom SNR colormaps with discontinuity (put any two numbers you want)
    ] = 'cividis',
    alpha:float = 1.0,
    colorbar_shrink:float = 1.0,
    colorbar_pad:float = 0.02,
    symmetric_colorbar:bool = False,
    circle_inner:float = None,
    circle_outer:float = None,
    fqpm_width: float = None,
    fqpm_angle: float = -4.835,
    lw: float = 1.5,
    pixel2arcsec: float = 0.11,
    distance_pc: float = None,
    metadata: dict = {}
):
    """
    Plots on the current ax the value of the input array
    as a colormesh.

    Parameters
    ----------
    image: np.ndarray 
        The image to plot. 2D array of shape (Ny, Nx), real.
    qmin: float, optional
        Minimum quantile to use for setting the colorbar range. Only used if vmin is not set. If qmax is not set, it will be set to 1 - qmin.
        Defaults to 0.001.
    qmax: float, optional
        Maximum quantile to use for setting the colorbar range. Only used if vmax is not set. If qmin is not set, it will be set to 1 - qmax.
        Defaults to None.
    vmin: float, optional
        Minimum value to use for the colorbar. If not set, it will be set based on the qmin quantile.
        Defaults to None.
    vmax: float, optional
        Maximum value to use for the colorbar. If not set, it will be set based on the qmax quantile.
        Defaults to None.
    log_scale: bool, optional
        Whether to use a logarithmic scale for the colorbar. If not set, it will be set to True if the ratio between vmax and vmin is greater than 1e3,
        and False otherwise.
        Defaults to None.
    symlog_threshold: float, optional
        Threshold for the symmetric logarithmic scale. Only used if log_scale is True.
        Defaults to None (no symlog).
    colorbar_label: str, optional
        Label to use for the colorbar. If not set, no colorbar will be displayed.
        Defaults to None.
    colormap: str, optional
        Colormap to use for the plot. Defaults to 'cividis'. Use 'hsv' for phase maps. Use 'bwr' for difference maps.
    alpha: float, optional
        Alpha value for the colormap. Defaults to 1.0 (no transparency).
    colorbar_shrink: float, optional
        Shrink factor for the colorbar. Defaults to 1.0 (no shrink).
    colorbar_pad: float, optional
        Padding between the colorbar and the plot. Defaults to 0.02.
    symmetric_colorbar: bool, optional
        Whether to use a symmetric colorbar around zero.
    circle_inner: float, optional
        If set, draws a circle of the specified inner radius on the plot and hides the rest of the image.
        In arcseconds.
    circle_outer: float, optional
        If set, draws a circle of the specified outer radius on the plot and hides the rest of the image.
        In arcseconds.
    fqpm_width: float, optional
        If set, draws a FQPM pattern on the plot with the specified width. The width is in the same units as the grid.
    fqpm_angle: float, optional
        Rotates the FQPM pattern by the specified angle in degrees.
        Defaults to -4.835 degrees, which is the angle of the FQPM for JWST MIRI. 
    lw: float, optional
        Line width for the FQPM pattern and the circles. Defaults to 1.5.
    pixel2arcsec: float, optional
        Pixel scale in arcseconds. Defaults to 0.11.
    distance_pc: float, optional
        Distance to the object in parsecs. If None, not used, by default None.
        If provided, the x axis of the plot will be in au instead of arcseconds,
        and circle radii needs to be provided in AU.
    metadata: dict, optional
        The provided dictionnary will be modified in place to add arguments
        to pass for an identical plot. For instance, if vmin and vmax are set automatically,
        they will be added to the metadata dict, so that the user can reproduce the same plot later,
        with: `plot_image2d(image, **metadata)`.
        
    """
    metadata.update({
        "distance_pc": distance_pc,
        "pixel2arcsec": pixel2arcsec,
    })
    
    rgrid = RGrid.from_image(image, distance_pc=distance_pc, pixel2arcsec=pixel2arcsec)
    if distance_pc is not None:
        rgrid = rgrid.to_au()
    rgrid.plot(
        image=image,
        qmin=qmin,
        qmax=qmax,
        vmin=vmin,
        vmax=vmax,
        log_scale=log_scale,
        symlog_threshold=symlog_threshold,
        colorbar_label=colorbar_label,
        colormap=colormap,
        alpha=alpha,
        colorbar_shrink=colorbar_shrink,
        colorbar_pad=colorbar_pad,
        symmetric_colorbar=symmetric_colorbar,
        circle_inner=circle_inner,
        circle_outer=circle_outer,
        fqpm_width=fqpm_width,
        fqpm_angle=fqpm_angle,
        lw=lw,
        metadata=metadata
    )




def plot_north_east(wcs: WCS = 0, color="black", relative_arrow_size:float = 0.1, relative_text_margin:float = 0.15):
    """
    Assumes a plot created with `plot_image2d` and adds north/east arrows to it.

    Parameters
    ----------
    wcs : WCS
        WCS object corresponding to the image. Create using `WCS(hdul[1].header)`.
        If float, assumes it to be an angle in radians, with 0 rad meaning north is up.
    color : str, optional
        Color of the arrows and text, by default "black".
    relative_arrow_size : float, optional
        Size of the arrows relative to the minimum axis size, by default 0.1.
    relative_text_margin : float, optional
        Margin from the tip of the arrows to place the text, by default 0.15.
    """
    RGrid.plot_north_east(wcs, color=color, relative_arrow_size=relative_arrow_size, relative_text_margin=relative_text_margin)


def plot_radial_profile(
    r_array: np.ndarray, profile_array: np.ndarray,
    contrast_scale: float = None, distance_pc: float = None,
    **kwargs
):
    """
    Plots a radial profile. Uses plt.<method>, therefore it uses the current subplot.
    
    Parameters
    ----------
    r_array : np.ndarray
        1D array representing the radial distances. Expected to be in arcseconds.
    profile_array : np.ndarray
        1D array representing the profile values at each radial distance. Are expected to be in Jy.
    contrast_scale : float, optional
        If provided, adds a twin y axis in contrast scale, by default None. Put the flux of the star here, in the same units 
        as the profile array (probably Jy).
    distance_pc : float, optional
        If provided, adds a twin x axis in au scale, by default None. Put the distance to the object here, in parsecs.
    """
    RGrid.plot_radial_profile(r_array, profile_array, contrast_scale=contrast_scale, distance_pc=distance_pc, **kwargs)