

import numpy as np
import astropy.units as u


# -------------- #
# !-- Angles --! #
# -------------- #

_arcsec2rad_factor = float(np.deg2rad(1/3600))
_rad2arcsec_factor = np.rad2deg(1) * 3600

def arcsec2rad(arcsec):
    """
    Returns
    -------
    rad: float | np.ndarray
        The input angle in radians. Same type as the input.
        Safe with tensors, and devices.
    """
    return arcsec * _arcsec2rad_factor

def rad2arcsec(rad):
    """
    Returns
    -------
    arcsec: float | np.ndarray
        The input angle in arcsec. Same type as the input.
        Safe with tensors, and devices.
    """
    return rad * _rad2arcsec_factor


# -------------- #
# !-- Fluxes --! #
# -------------- #

def flux_wm2um_to_jy(wavelength, flux_lambda):
    """
    Converts W/m2/um to Jy.
    
    Parameters
    ----------
    wavelength : float | np.ndarray | u.Quantity
        The wavelength for which to perform the conversion. Must either be in meter or be a Quantity (conversion will be handeled by astropy)
    flux_lambda: float | np.ndarray | u.Quantity
        The flux to convert. Must either be in W/m^2/um or be a Quantity (conversion will be handeled by astropy)
    
    Returns
    -------
    flux : u.Quantity
        The flux in Jy.
    """
    
    if not isinstance(flux_lambda, u.Quantity):
        flux_lambda = flux_lambda * u.W / (u.m**2 * u.um)
    if not isinstance(wavelength, u.Quantity):
        wavelength = wavelength * u.m
        
    flux_jy = flux_lambda.to(u.Jy, equivalencies=u.spectral_density(wavelength))
    return flux_jy


def flux_jy_to_wm2um(wavelength, flux_jy) -> u.Quantity:
    """
    Converts Jy to W/m2/um.
    
    Parameters
    ----------
    wavelength : float | np.ndarray | u.Quantity
        The wavelength for which to perform the conversion. Must either be in meter or be a Quantity (conversion will be handeled by astropy)
    flux_nu: float | np.ndarray | u.Quantity
        The flux to convert. Must either be in Jy or be a Quantity (conversion will be handeled by astropy)
    
    Returns
    -------
    flux : float | np.ndarray | u.Quantity
        The flux in Jy. If the input was a Quantity, a Quantity will be returned.
    """
    if not isinstance(flux_jy, u.Quantity):
        flux_jy = flux_jy * u.Jy
    if not isinstance(wavelength, u.Quantity):
        wavelength = wavelength * u.m
        
    flux_wm2um = flux_jy.to(u.W / (u.m**2 * u.um), equivalencies=u.spectral_density(wavelength))
    return flux_wm2um


def flux_Mjysr_to_jypxl(flux, pixel_scale_arcsec = 0.11):
    """
    Converts MJy/sr to Jy/pxl.
    
    Function to convert units of flux on the detector. Does not handle astropy units, 
    as I don't know what I should put as the unit of one pixel.
    
    Parameters
    ----------
    flux: float | nd.ndarray
        Flux (or 2D detector image) in MJy/sr (the standard unit for a JWST observation)
    pixel_scale_arcsec: float
        How many arcseconds does the width of the pixel represent. Defaults to 0.11 (JWST MIRI)
    
    Returns
    -------
    flux: float | np.ndarray
        Flux in Jy/pxl.
    """
    converstion_factor = (
        (pixel_scale_arcsec * np.pi) / (180*3600)
    )**2 # from MJy / sr to MJy / pixel
    converstion_factor *= 1e6 # from MJy to Jy
    return flux * converstion_factor




if __name__ == "__main__":
    from oakley import *


    # 1. Test back and forth conversion of angles
    angle_arcsec = 1
    angle_rad = arcsec2rad(angle_arcsec)

    Message("Checking angular conversions...", "#").list({
        "One arcsec in radians": angle_rad,
        "One arcsec converted back to arcsec": rad2arcsec(angle_rad)
    })

    # 2. Test back and forth conversion of fluxes
    wavelength = 10 * u.um
    flux_lambda = 1e-10 * u.W / (u.m**2 * u.um)
    flux_jy = flux_wm2um_to_jy(wavelength, flux_lambda)
    flux_jy_unitless = flux_wm2um_to_jy(wavelength.to(u.m).value, flux_lambda.value)

    Message("Checking flux conversions...", "#").list({
        "Flux in Jy": flux_jy,
        "Flux in Jy (unitless)": flux_jy_unitless,
        "Flux converted back to W/m2/um": flux_jy_to_wm2um(wavelength, flux_jy),
        "Flux converted back to W/m2/um (unitless)": flux_jy_to_wm2um(wavelength.to(u.m).value, flux_jy_unitless)
    })