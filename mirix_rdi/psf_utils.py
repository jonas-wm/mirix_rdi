
from oakley import *
import numpy as np
from .decorators import check_imports, check_paths
from .fft_utils import shift_image, crop_to, pad_to, adjust_to, _get_shape_from
from functools import lru_cache


# ---------------------- #
# !-- PSF Generation --! #
# ---------------------- #

@check_imports("stpsf")
@check_paths("STPSF_PATH")
@lru_cache(maxsize=128)
def get_psf(
    filter:str,
    x_offset_arcsec:float = 0, y_offset_arcsec:float = 0,
    x_offset_pixels:float = None, y_offset_pixels:float = None,
    fov_arcsec:float = 320*0.11,
    fov_pixels:int = None,
    center_psf:bool = False,
    _remove_coronagraphic_mask: bool = False,
    date:str = None,
    nlambda:int = 1,
    oversample:int = 1,
    downsample_factor:int = 1
):
    """
    Generates a MIRI coronagraphic PSF at specified offsets.

    Parameters
    ----------
    filter : str
        MIRI filter (e.g., F1140C, F1550W, etc.). This fixes the type of image (coronagraphic or not).
    x_offset_arcsec, y_offset_arcsec : float
        Offset in arcseconds. Overriden with pixel offsets if provided.
    x_offset_pixels, y_offset_pixels : float, optional
        Offset in pixels. If provided, these override the arcsecond offsets. Default is None.
    fov_arcsec : float, optional
        Field of view in arcseconds. Overriden with pixel FOV if provided.
    fov_pixels : int, optional
        Field of view in pixels. If provided, this overrides the arcsecond FOV.
    center_psf : bool, optional
        Recenters an off-axis PSF on the output array.
    remove_coronographic_mask : bool, optional
        If True, remove the coronographic mask from the PSF (only for coronographic filters). Default is False. Put True to compute the PSF attenuation by the coronographic mask, by comparing with and without.
        Also usefull if one wants to convolve signal with a PSF.
    date : str, optional
        Date of the OPD to use for the PSF generation. If None, the default OPD will be used. The date should be in the format "YYYY-MM-DD".
    nlambda : int, optional
        Number of wavelength samples to use in the PSF generation. Default is 1 (monochromatic).
    oversample : int, optional
        Oversampling factor for the PSF. Default is 1 (no oversampling).
    downsample_factor : int, optional
        Downsampling factor to apply to the generated PSF. Default is 1 (no downsampling).
        Must be a positive integer and divisor of the oversampling factor.
    """
    import stpsf
    

    # 1. Convert offsets and FOV to pixels
    if x_offset_pixels is None:
        x_offset_pixels = x_offset_arcsec / 0.11
    if y_offset_pixels is None:
        y_offset_pixels = y_offset_arcsec / 0.11
    if fov_pixels is None:
        fov_pixels = np.ceil(fov_arcsec / 0.11).astype(int)
    
    # 2. Check filter name
    filter = filter.split("_")[-1].split("/")[-1]
    filter = filter.upper()
    assert filter.startswith("F") and filter.endswith(("C", "W")) or filter=="FND", "Filter name should be in the format 'FxxxxC' or 'FxxxxW' (e.g., F1140C, F1550W, etc.)"

    assert oversample % downsample_factor == 0, "Downsampling factor must be a divisor of the oversampling factor."

    # 3. Prepare MIRI generator
    miri = stpsf.MIRI()
    miri.filter = filter
    miri.options["output_mode"] = "oversampled"

    if date is not None:
        miri.load_wss_opd_by_date(date, choice="closest", verbose=False)
    
    if filter.endswith("C"):
        # add the coronagraph
        miri.pupil_mask = "MASKFQPM"
        if not _remove_coronagraphic_mask:
            miri.image_mask = f"FQPM{filter[1:-1]}"
        

        # remove the pupil shear
        miri.options["pupil_shift_x"] = 0
        miri.options["pupil_shift_y"] = 0
        miri.options["jitter"] = None

    miri.options["source_offset_x"] = x_offset_pixels * 0.11
    miri.options["source_offset_y"] = y_offset_pixels * 0.11

    # 4. Generate the PSF
    psf = miri.calc_psf(
        nlambda = nlambda,
        fov_pixels=fov_pixels,
        add_distortion = False,
        oversample = oversample
    )['OVERSAMP'].data

    # 5. Post process
    if center_psf:
        psf = shift_image(psf, -x_offset_pixels, -y_offset_pixels)
    
    if downsample_factor > 1:
        psf = psf.reshape(
            psf.shape[0]//downsample_factor, downsample_factor,
            psf.shape[1]//downsample_factor, downsample_factor
        ).sum(axis=(1, 3))
    return psf


@check_imports("stpsf")
@check_paths("STPSF_PATH")
@lru_cache(maxsize=128)
def get_psf_nrc(
    filter:str,
    detector:str = None,
    coronagraphic_mask:str = None,
    pupil:str = None,
    x_offset_arcsec:float = 0, y_offset_arcsec:float = 0,
    x_offset_pixels:float = None, y_offset_pixels:float = None,
    fov_arcsec:float = None,
    fov_pixels:int = 320,
    center_psf:bool = False,
    _remove_coronagraphic_mask: bool = False,
    date:str = None,
    nlambda:int = 1,
    oversample:int = 1,
    downsample_factor:int = 1
):
    """
    Generates a NIRCam coronagraphic PSF at specified offsets.

    Parameters
    ----------
    filter : str
        NIRCam filter (e.g., F200W, F444W, etc.). This fixes the type of image (coronagraphic or not).
    detector : str
        NIRCam detector (e.g., "NRCA1", "NRCB2", etc.).
    coronagraphic_mask : str, optional
        NIRCam coronagraphic mask (e.g., "MASK210R", "MASK335R", etc.). Default is None (no coronagraphic mask).
    pupil : str, optional
        NIRCam pupil.
    x_offset_arcsec, y_offset_arcsec : float
        Offset in arcseconds. Overriden with pixel offsets if provided.
    x_offset_pixels, y_offset_pixels : float, optional
        Offset in pixels. If provided, these override the arcsecond offsets. Default is None.
    fov_arcsec : float, optional
        Field of view in arcseconds. Overriden with pixel FOV if provided.
    fov_pixels : int, optional
        Field of view in pixels. If provided, this overrides the arcsecond FOV.
    center_psf : bool, optional
        Recenters an off-axis PSF on the output array.
    remove_coronagraphic_mask : bool, optional
        If True, remove the coronagraphic mask from the PSF (only for coronagraphic filters). Default is False. Put True to compute the PSF attenuation by the coronagraphic mask, by comparing with and without.
        Also usefull if one wants to convolve signal with a PSF.
    nlambda : int, optional
        Number of wavelength samples to use in the PSF generation. Default is 1 (monochromatic).
    oversample : int, optional
        Oversampling factor for the PSF. Default is 1 (no oversampling).
    downsample_factor : int, optional
        Downsampling factor to apply to the generated PSF. Default is 1 (no downsampling).
        Must be a positive integer and divisor of the oversampling factor.
    """

    # sooo much pain, when changing one property of the nrc objects, it changes other stuff as well

    # 2. Check filter name
    filter = filter.split("_")[-1].split("/")[-1]
    filter = filter.upper()
    assert filter.startswith("F") and filter.endswith(("W", "M", "N")), "Filter name should be in the format 'FxxxW', 'FxxxM', or 'FxxxN' (e.g., F410N, F430M, F444W, etc.)"

    import stpsf
    nrc = stpsf.NIRCam()
    nrc.filter = filter.upper()

    pixel2arcsec = nrc.pixelscale


    # 1. Convert offsets and FOV to pixels
    if x_offset_pixels is None:
        x_offset_pixels = x_offset_arcsec / pixel2arcsec
    if y_offset_pixels is None:
        y_offset_pixels = y_offset_arcsec / pixel2arcsec
    #if fov_pixels is None:
    #    fov_pixels = np.ceil(fov_arcsec / pixel2arcsec).astype(int)
    if fov_arcsec is not None:
        fov_pixels = np.ceil(fov_arcsec / pixel2arcsec).astype(int)
    
    
    assert oversample % downsample_factor == 0, "Downsampling factor must be a divisor of the oversampling factor."

    # 3. Prepare NIRCam generator
    nrc = stpsf.NIRCam()
    nrc.filter = filter.upper()
    #nrc.detector = detector.upper()
    nrc.options["output_mode"] = "oversampled"
    #if channel is not None:
        #nrc.options["channel"] = channel.upper()
    #    nrc.channel = channel.upper()

    if date is not None:
        nrc.load_wss_opd_by_date(date, choice="closest", verbose=False)

    if pupil is not None and pupil.upper() != "NONE":
        nrc.pupil_mask = pupil.upper()
    if (not _remove_coronagraphic_mask) and coronagraphic_mask is not None and coronagraphic_mask.upper() != "NONE":
        nrc.image_mask = coronagraphic_mask.upper()
        
    # remove the pupil shear
    nrc.options["pupil_shift_x"] = 0
    nrc.options["pupil_shift_y"] = 0
    nrc.options["jitter"] = None

    nrc.options["source_offset_x"] = x_offset_pixels * pixel2arcsec
    nrc.options["source_offset_y"] = y_offset_pixels * pixel2arcsec

    nrc.filter = filter.upper()
    if detector is not None:
        nrc.detector = detector.upper()

    nrc.pixelscale = pixel2arcsec
        
    # 4. Generate the PSF
    psf = nrc.calc_psf(
        nlambda = nlambda,
        fov_pixels=fov_pixels,
        add_distortion = False,
        oversample = oversample
    )['OVERSAMP'].data

    # 5. Post process
    if center_psf:
        psf = shift_image(psf, -x_offset_pixels, -y_offset_pixels)
    
    if downsample_factor > 1:
        psf = psf.reshape(
            psf.shape[0]//downsample_factor, downsample_factor,
            psf.shape[1]//downsample_factor, downsample_factor
        ).sum(axis=(1, 3))
    return psf
    




# --------------------- #
# !-- PSF transform --! #
# --------------------- #

def make_psf_odd(psf: np.ndarray, dim: int = None) -> np.ndarray:
    """
    Takes a PSF and makes it odd-sized by cropping
    the last row and column if necessary and shifting
    the image by half a pixel to center it, if necessary.

    Parameters
    ----------
    psf: np.ndarray
        PSF for which to make odd-sized.
    dim: int, optional
        The dimension along which to make the PSF odd. If None, both dimensions are made odd.

    Notes
    -----
    `make_psf_even` and `make_psf_odd` are reciprocal functions.
    """
    assert psf.ndim == 2, "PSF must be a 2D array"
    if dim is not None and dim < 0:
        dim = psf.ndim - dim
    
    dx, dy = 0,0

    if dim in [None, 0]:
        if psf.shape[0] % 2 == 0:
            psf = psf[1:, :]
            dy = 0.5
    if dim in [None, 1]:
        if psf.shape[1] % 2 == 0:
            psf = psf[:, 1:]
            dx = 0.5
    if dx != 0 or dy != 0:
        psf = shift_image(psf, dx, dy)
    return psf

def make_psf_even(psf: np.ndarray, dim: int = None) -> np.ndarray:
    """
    Takes a PSF and makes it even-sized by padding
    a row and column of zeros if necessary and shifting
    the image by half a pixel to center it, if necessary.

    Parameters
    ----------
    d

    Notes
    -----
    `make_psf_even` and `make_psf_odd` are reciprocal functions.
    """
    assert psf.ndim == 2, "PSF must be a 2D array"
    if dim is not None and dim < 0:
        dim = psf.ndim - dim
    
    dx, dy = 0,0

    if dim in [None, 0]:
        if psf.shape[0] % 2 != 0:
            psf = np.pad(psf, ((1,0),(0,0)), mode='constant')
            dy = -0.5
    if dim in [None, 1]:
        if psf.shape[1] % 2 != 0:
            psf = np.pad(psf, ((0,0),(1,0)), mode='constant')
            dx = -0.5
    if dx != 0 or dy != 0:
        psf = shift_image(psf, dx, dy)
    return psf


def make_psf_match_parity(psf: np.ndarray, shape: tuple[int, int] | np.ndarray):
    """
    Takes a PSF and crops / pad and recenters to make it match the parity of the given shape.
    """
    shape = _get_shape_from(shape)
    if psf.shape[0] % 2 != shape[0] % 2:
        if psf.shape[0] % 2 == 0:
            psf = make_psf_odd(psf, dim=0)
        else:
            psf = make_psf_even(psf, dim=0)
    if psf.shape[1] % 2 != shape[1] % 2:
        if psf.shape[1] % 2 == 0:
            psf = make_psf_odd(psf, dim=1)
        else:
            psf = make_psf_even(psf, dim=1)
    return psf

def adjust_psf(psf: np.ndarray, shape: tuple[int, int] | np.ndarray) -> np.ndarray:
    """
    Adjusts the PSF to match the parity of the given shape, and then pads / crops it to the desired size.
    """
    return adjust_to(make_psf_match_parity(psf, shape), shape)



if __name__ == "__main__":
    

    
    # ------------------ #
    # !-- Imager PSF --! #
    # ------------------ #

    Message.title("Imager PSF")
    with Task("Generating F1500W PSF"):
        psfF1500W = get_psf("F1500W")

    # ------------------------- #
    # !-- Coronagraphic PSF --! #
    # ------------------------- #

    Message.title("Coronagraphic PSF")
    with Task("Generating F1140C Coronagraphic PSF (oversampled)"):
        psfF1140C = get_psf("F1140C", nlambda=3, oversample=4, downsample_factor=4)


    # -------------------- #
    # !-- Off axis PSF --! #
    # -------------------- #

    Message.title("Off-axis PSF")
    with Task("Generating F1140C Off-axis PSF"):
        psfF1140C_off = get_psf("F1140C", x_offset_arcsec=1, y_offset_arcsec=0)

    # ------------------- #
    # !-- No Mask PSF --! #
    # ------------------- #

    Message.title("No Mask PSF")
    with Task("Generating F1140C PSF without Coronagraphic Mask"):
        psfF1140C_no_mask = get_psf("F1140C", _remove_coronagraphic_mask=True)


    # ---------------- #
    # !-- Plotting --! #
    # ---------------- #

    from .rgrid import RGrid
    rgrid = RGrid.from_image(psfF1500W)

    import matplotlib.pyplot as plt
    plt.figure(figsize=(15, 10))
    plt.subplot(2, 2, 1)
    rgrid.plot(psfF1500W)
    plt.title("F1500W Imager PSF")
    plt.subplot(2, 2, 2)
    rgrid.plot(psfF1140C)
    plt.title("F1140C Coronagraphic PSF")
    plt.subplot(2, 2, 3)
    rgrid.plot(psfF1140C_off)
    plt.scatter(
        1, 0, color="red", s=3
    )
    plt.title("F1140C Off-axis PSF")
    plt.subplot(2, 2, 4)
    rgrid.plot(psfF1140C_no_mask)
    plt.title("F1140C PSF without Coronagraphic Mask")
    plt.tight_layout()
    plt.show()


