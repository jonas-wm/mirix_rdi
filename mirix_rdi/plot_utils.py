
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.animation import FuncAnimation
import numpy as np
from oakley import Task, Message, cstr
from typing import Literal


# ------------------- #
# !-- Pixel Scale --! #
# ------------------- #

def get_xy_arcsec(image_array2d: np.ndarray, pixel2arcsec: float = 0.11, meshgrid: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns the x and y axis in arcsec, centered on the image. Note: np.meshgrid is not identical to np.indices. However, since x and y axis are symetric,
    and we only use this for computing a radial distance (to the center of the array), both are equivalent here.
    
    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image. This provides the shape.
    pixel2arcsec : float, optional
        Pixel scale in arcseconds per pixel, by default 0.11, which corresponds to MIRI.
    meshgrid : bool, optional
        Whether to return meshgrid arrays (suitable for pcolormesh), by default False (just returns 2 1D arrays)   
    
    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        x and y axis in arcseconds. x and y are 1D if meshgrid is False, else 2D arrays. They are all centered on the image.
    """
    y0, x0 = (np.array(image_array2d.shape) - 1) / 2 
    x = (np.arange(image_array2d.shape[1]) - x0) * pixel2arcsec
    y = (np.arange(image_array2d.shape[0]) - y0) * pixel2arcsec
    
    if meshgrid:
        x, y = np.meshgrid(x, y)
        # is this the same as X[None, :], Y[:, None] ? --> No
        # but np.sqrt(X[None, :]**2 + Y[:, None]**2) is the same as np.sqrt(X**2 + Y**2) when X, Y = np.meshgrid(x, y) thanks to broadcast
    return x, y

def get_r_arcsec(image_array2d: np.ndarray, pixel2arcsec: float = 0.11, star_pos_arcsec: tuple[float, float] = None) -> np.ndarray:
    """
    Returns the radial distance array in arcsec, centered on the image.
    
    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image. This provides the shape.
    pixel2arcsec : float, optional
        Pixel scale in arcseconds per pixel, by default 0.11, which corresponds to MIRI.
    star_pos_arcsec : tuple[float, float], optional
        Position of the star in arcseconds (x, y). If None, assumes center of the image, by default None. Star position is relative to image center!!
    
    Returns
    -------
    np.ndarray
        2D array of radial distances in arcseconds, centered on the image. Same shape as image_array2d.
    """
    X, Y = get_xy_arcsec(image_array2d, pixel2arcsec=pixel2arcsec, meshgrid=True)
    if star_pos_arcsec is not None:
        X -= star_pos_arcsec[0]
        Y -= star_pos_arcsec[1]
    R = np.sqrt(X**2 + Y**2)
    return R


def get_theta_arcsec(image_array2d: np.ndarray, pixel2arcsec: float = 0.11) -> np.ndarray:
    """
    Returns the angular coordinate array in arcsec, centered on the image.
    
    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image. This provides the shape.
    pixel2arcsec : float, optional
        Pixel scale in arcseconds per pixel, by default 0.11, which corresponds to MIRI.
    
    Returns
    -------
    np.ndarray
        2D array of angular coordinates in arcseconds, centered on the image. Same shape as image_array2d.
    """
    X, Y = get_xy_arcsec(image_array2d, pixel2arcsec=pixel2arcsec, meshgrid=True)
    Theta = np.arctan2(Y, X)
    return Theta



# -------------------- #
# !-- Heatmap Plot --! #
# -------------------- #

def plot_image2d(
    image_array2d: np.ndarray,
    qmin:float = 0.001,
    qmax:float = None,
    vmin:float = None,
    vmax:float = None,
    log_scale:bool = None,
    pixel2arcsec: float = 0.11,
    colorbar_label:str = 'Flux [Jy/pixel]',
    colorbar_shrink:float = None,
    symetric_colorbar:bool = False,
    colormap:Literal['viridis', 'plasma', 'inferno', 'magma', 'cividis', 'bwr', 'hsv'] = 'cividis'
):
    """
    Plots a 2D image with a colorbar. Uses plt.<method>, therefore it uses the current subplot.
    Sets x and y labels, and colorbar label.
    
    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image. For the plot, the image is expected to be in Jy. Otherwise 
        just change the colorbar label accordingly.
    qmin : float, optional
        Quantile for the bottom of the colorbar, by default 0.001.
    qmax : float, optional
        Quantile for the top of the colorbar, by default None, which sets it equal to `1-qmin`.
    vmin : float, optional
        Absolute value for the top of the colorbar, by default None. If provided, this overrides qmax.
    vmax : float, optional
        Absolute value for the bottom of the colorbar, by default None. If provided, this overrides qmin.
    log_scale : bool, optional
        Whether to use a logarithmic scale for the colorbar, by default None. If None, it is determined automatically based on the
        values of vmin and vmax.
    pixel2arcsec : float, optional
        Pixel scale in arcseconds per pixel, by default 0.11. If set to 1, then axes are in pixels.
        This sets the x and y ticks.
    colorbar_label : str, optional
        Label for the colorbar, by default 'Flux [Jy/pixel]'. If None, no colorbar is shown.
    colorbar_shrink : float, optional
        Shrink factor for the colorbar, by default None. If None, no shrinking is applied.
        Just makes the colorbar appear smaller.
    symetric_colorbar : bool, optional
        Wether to make the colorbar symetric around 0, which is useful for residual maps. If True,
        vmin and vmax are set to be symetric around 0, based on the maximum of their absolute values. By default False.
    colormap : str, optional
        Colormap to use for the plot, by default 'cividis'. Can be any matplotlib colormap, but 'viridis', 'plasma', 'inferno', 'magma' and'cividis'
        are recommended for scientific plots,  `bwr` is good for residual maps, and `hsv` is good for phase maps.
    """
    X, Y = get_xy_arcsec(image_array2d, pixel2arcsec=pixel2arcsec)
    Z = image_array2d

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
    
    if log_scale:
        plt.pcolormesh(X, Y, Z, shading='auto', cmap=colormap, norm=LogNorm(vmin=vmin, vmax=vmax))
    else:
        plt.pcolormesh(X, Y, Z, shading='auto', cmap=colormap, vmin=vmin, vmax=vmax)
        
    if colorbar_label is not None:
        if colorbar_shrink is None:
            plt.colorbar(label=colorbar_label)
        else:
            plt.colorbar(label=colorbar_label, shrink=colorbar_shrink)

    plt.xlabel("Separation [arcsec]")
    plt.ylabel("Separation [arcsec]")
    plt.gca().set_aspect('equal', adjustable='box')



# ---------------------- #
# !-- WCS North East --! #
# ---------------------- #


from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
import astropy.units as u


def plot_north_east(wcs: WCS):
    """
    Assumes a plot created with `plot_image2d` and adds north/east arrows to it.

    Parameters
    ----------
    wcs : WCS
        WCS object corresponding to the image. Create using `WCS(hdul[1].header)`
    pixel2arcsec : float, optional
        Pixel scale in arcseconds per pixel, by default 0.11. Necessary to know where 
        to place the arrows in arcseconds (or in pixel units).
    """
    ax = plt.gca()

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

    # Normalize and scale
    min_axis = min(np.diff(ax.get_xlim()), np.diff(ax.get_ylim()))[0]
    L = 0.1 * min_axis

    north_vec = north_vec / np.linalg.norm(north_vec) * L
    east_vec  = east_vec  / np.linalg.norm(east_vec)  * L

    # Origin (top-left-ish)
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    ox = x_min + 0.15 * (x_max - x_min)
    oy = y_max - 0.15 * (y_max - y_min)

    ax.quiver(ox, oy, east_vec[0], east_vec[1],
              angles='xy', scale_units='xy', scale=1, color='black')
    ax.quiver(ox, oy, north_vec[0], north_vec[1],
              angles='xy', scale_units='xy', scale=1, color='black')

    ax.text(ox + east_vec[0]*1.15, oy + east_vec[1]*1.15, 'E',
            ha='center', va='center', fontweight='bold')
    ax.text(ox + north_vec[0]*1.15, oy + north_vec[1]*1.15, 'N',
            ha='center', va='center', fontweight='bold')



# ---------------------- #
# !-- Radial Profile --! #
# ---------------------- #

def plot_radial_profile(r_array: np.ndarray, profile_array: np.ndarray, contrast_scale: float = None, **kwargs):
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
    """
    plt.plot(r_array, np.abs(profile_array), **kwargs)
    plt.ylabel("Flux [Jy]")
    plt.xlabel("Separation [arcsec]")
    plt.yscale("log")
    plt.grid(which='both', ls='--', alpha=0.5)
    plt.xlim(left=0)
    
    # add a twin y axis in contrast scale if requested
    if contrast_scale is not None:
        ax1 = plt.gca()
        ax2 = ax1.twinx()

        # 1) make the twin use the same scale and limits
        ax2.set_yscale("log")
        ax2.set_ylim(ax1.get_ylim())

        # 2) dynamic formatter: show flux/contrast_scale
        def contrast_formatter(val, pos):
            # val is the axis tick value (same units as ax1)
            return f"{val/contrast_scale:.1e}"
        
        from matplotlib import ticker as mticker
        ax2.yaxis.set_major_formatter(mticker.FuncFormatter(contrast_formatter))

        ax2.set_ylabel("Contrast")
        # set current axis back to ax1
        plt.sca(ax1)
            


# ----------- #
# !-- GIF --! #
# ----------- #

def make_gif(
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
    colorbar_shrink:float = None,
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

        X, Y = get_xy_arcsec(image_sequence[0], pixel2arcsec=pixel2arcsec)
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
        ax.set_xlabel("Separation [arcsec]" if pixel2arcsec != 1 else "Separation [pixels]")
        ax.set_ylabel("Separation [arcsec]" if pixel2arcsec != 1 else "Separation [pixels]")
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
    
    

