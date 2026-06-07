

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

def convert_wm2m_to_jy(wavelength:float, flux_lambda:float) -> float:
    """
    Converts W/m2/m to Jy.
    
    Parameters
    ----------
    wavelength : float
        The wavelength (in meters) for which to perform the conversion.
    flux_lambda: float
        The flux (in W/m^2/m)to convert.

    Returns
    -------
    flux : float
        The flux in Jy.
    """
    flux_lambda = flux_lambda * u.W / (u.m**2 * u.m)
    wavelength = wavelength * u.m
    return flux_lambda.to(u.Jy, equivalencies=u.spectral_density(wavelength)).value

def convert_jy_to_wm2m(wavelength:float, flux_jy:float) -> float:
    """
    Converts Jy to W/m2/m.
    
    Parameters
    ----------
    wavelength : float
        The wavelength (in meters) for which to perform the conversion.
    flux_jy: float
        The flux (in Jy) to convert.

    Returns
    -------
    flux : float
        The flux in W/m^2/m.
    """
    flux_jy = flux_jy * u.Jy
    wavelength = wavelength * u.m
    return flux_jy.to(u.W / (u.m**2 * u.m), equivalencies=u.spectral_density(wavelength)).value



def convert_Mjysr_to_jypxl(flux, pixel2arcsec = 0.11):
    """
    Converts MJy/sr to Jy/pxl.
    
    Function to convert units of flux on the detector. Does not handle astropy units, 
    as I don't know what I should put as the unit of one pixel.
    
    Parameters
    ----------
    flux: float | nd.ndarray
        Flux (or 2D detector image) in MJy/sr (the standard unit for a JWST observation)
    pixel2arcsec: float
        How many arcseconds does the width of the pixel represent. Defaults to 0.11 (JWST MIRI)
    
    Returns
    -------
    flux: float | np.ndarray
        Flux in Jy/pxl.
    """
    converstion_factor = (
        (pixel2arcsec * np.pi) / (180*3600)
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
    flux_lambda = 1 * u.W / (u.m**2 * u.m)
    flux_jy = convert_wm2m_to_jy(wavelength.to(u.m).value, flux_lambda.to(u.W / (u.m**2 * u.m)).value)
    flux_lambda_converted_back = convert_jy_to_wm2m(wavelength.to(u.m).value, flux_jy)

    Message("Checking flux conversions...", "#").list({
        "Flux in Jy": flux_jy,
        "Flux converted back to W/m2/um": flux_lambda_converted_back
    })