
from oakley import *
import numpy as np
from .decorators import check_imports, check_paths
from .fft_utils import shift_image, crop_to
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
    fov_arcsec:float = 256*0.11,
    fov_pixels:int = None,
    center_psf:bool = False,
    _remove_coronographic_mask: bool = False,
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
        if not _remove_coronographic_mask:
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
        psfF1140C_no_mask = get_psf("F1140C", _remove_coronographic_mask=True)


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


