from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import numpy.lib.recfunctions as rfn
from numpy.typing import NDArray

from ._anacal.fpfs import ForceTask as _ForceTask
from ._anacal.psfmodel import resize_array
from ._anacal.fpfs import (
    FpfsImage,
)
from ._anacal.fpfs import catalog_columns as _catalog_columns
from ._anacal.fpfs import direct_catalog_columns as _direct_columns
from ._anacal.fpfs import direct_shapelets as _direct_shapelets
from ._anacal.fpfs import flux_family_columns as _flux_family_columns
from ._anacal.fpfs import gauss_kernel_rfft as _gauss_kernel_rfft
from ._anacal.fpfs import get_kmax as _get_kmax
from ._anacal.fpfs import m00_to_flux as _m00_to_flux
from ._anacal.fpfs import (
    measure_fpfs,
    measure_fpfs_shape,
    measure_shapelets_dg,
)
from ._anacal.fpfs import shapelets2d as _shapelets2d
from ._anacal.fpfs import shapelets2d_func as _shapelets2d_func
from ._anacal import renoise as renoise_mod
from ._anacal.image import Image
from ._anacal.task import THRESHOLD_REF_MAG_ZERO
from ._anacal.task import KLIM_PIX as _KLIM_PIX
from .psf import BasePsf

# Lower bound on the per-kernel flux uncertainty.  A noiseless image gives
# std_m00 == 0, which would make s2n and its shear response infinite; this
# floor keeps those columns finite without affecting any real measurement.
FLUX_ERR_MIN = 1e-8


# Shear-estimator order -> highest shapelet order of the basis.  The
# 2nd-order estimator e = m22 / (m00 + c0) needs m40 and m44 for de/dg
# and m42 for the trace-size response dm20/dg = -sqrt(6) m42, so its
# basis runs through m44 (9 modes); the 4th-order estimator
# q = m42 / (m00 + c0) needs m60 and m64 for dq/dg, so its basis runs
# through m64 (12 modes).
SHAPE_ORDER_DEFAULT = 2
_SHAPELET_NORDER = {2: 4, 4: 6}


def shapelet_norder(shape_order: int) -> int:
    """Highest shapelet order of the basis for a shear-estimator order.

    Args:
        shape_order (int): 2 (e, with the trace-size response) or 4
            (e and q).

    Returns:
        int: ``norder`` for :func:`shapelets2d`: 4 (9 modes through
        m44) or 6 (12 modes through m64).
    """
    try:
        return _SHAPELET_NORDER[int(shape_order)]
    except (KeyError, ValueError, TypeError):
        raise ValueError(
            f"shape_order must be 2 or 4, got {shape_order!r}"
        ) from None


# ---------------------------------------------------------------------
# Size of the fpfs1 kernel: the PSF's alone, or the PSF's plus the
# galaxy's own, sigma^2 = 2 sigma_PSF^2 + sigma_g^2, with sigma_g^2 from
# the detection catalog (FpfsConfig.kernel_size_from).
# ---------------------------------------------------------------------
# detection-catalog columns the galaxy size sigma_g^2 [arcsec^2] and its
# shear response are read from (see table.h galRow)
KERNEL_SIZE_COLUMNS = {
    "psf": (),
    # the FPFS moments m0 and m2 of the detection stage
    # and their uncertainty
    "fpfs": (
        "fpfs_size2", "fpfs_dsize2_dg1", "fpfs_dsize2_dg2",
        "fpfs_size2_err", "fpfs_dsize2_err_dg1", "fpfs_dsize2_err_dg2",
    ),
    # the intrinsic covariance of the Gaussian model fit
    "model": (
        "mxx", "myy", "dmxx_dg1", "dmxx_dg2", "dmyy_dg1", "dmyy_dg2"
    ),
}
#: Token of the extra flux-only kernels measured with fpfs1
#: (``FpfsConfig.flux_gauss_sigmas``): columns ``flux_gauss1``,
#: ``dflux_gauss1_dg1``, ..., ``s2n_gauss2``, ``ds2n_gauss2_dg2``.
FLUX_GAUSS_KERNEL = "gauss"
# relative width of the smooth clamps of the size map (in sigma^2)
_SIZE_CLAMP_EPS = 0.02
#: default cap [arcsec] of the galaxy size sigma_g, the same in all bands
GALAXY_SIGMA_MAX = 1.2
# the cap starts to act at this fraction of it (1 arcsec by default);
# smaller galaxies keep their size exactly
_SIZE_CAP_START = 1.0 / 1.2


def _smooth_max(y, lo, eps):
    """``lo`` for y << lo, ``y`` for y >> lo, C-infinity in between;
    returns the value, d/dy and d2/dy2 (ngmix rmodel.h smooth_max)."""
    d = y - lo
    r = np.sqrt(d * d + eps * eps)
    return lo + 0.5 * (d + r), 0.5 * (1.0 + d / r), 0.5 * eps**2 / r**3


def _smooth_cap(y, start, hi):
    """Exactly ``y`` up to ``start``, then a smooth approach to ``hi``
    (tanh: value, slope and curvature are continuous at ``start``);
    returns the value, d/dy and d2/dy2."""
    width = hi - start
    t = np.tanh(np.maximum(y - start, 0.0) / width)
    slope = 1.0 - t * t
    return np.where(y > start, start + width * t, y), slope, (
        -2.0 * t * slope / width
    )


def galaxy_size2(detection: NDArray, size_from: str):
    """The galaxy's intrinsic variance per axis, sigma_g^2 [arcsec^2],
    and its shear responses, from the columns of the detection catalog.

    Args:
        detection (NDArray): the detection catalog with the columns
            ``KERNEL_SIZE_COLUMNS[size_from]``.
        size_from (str): ``"fpfs"``: ``fpfs_size2``, from the FPFS
            moments of the detection stage; ``"model"``: (mxx + myy) / 2
            of the Gaussian model fit.

    Returns:
        tuple[NDArray, NDArray, NDArray]: value and responses to g1, g2.
    """
    columns = kernel_size_columns(size_from)
    missing = [c for c in columns if c not in (detection.dtype.names or ())]
    if missing or not columns:
        raise ValueError(
            f"kernel_size_from={size_from!r}: the detection catalog lacks "
            f"the size columns {missing}"
        )
    v = [np.asarray(detection[c], dtype=np.float64) for c in columns]
    if size_from == "fpfs":
        return v[0], v[1], v[2]
    return 0.5 * (v[0] + v[1]), 0.5 * (v[2] + v[4]), 0.5 * (v[3] + v[5])


def kernel_size_columns(size_from: str) -> tuple:
    """``KERNEL_SIZE_COLUMNS[size_from]``; ValueError if unknown."""
    if size_from not in KERNEL_SIZE_COLUMNS:
        raise ValueError(
            "kernel_size_from must be one of "
            f"{sorted(KERNEL_SIZE_COLUMNS)}, got {size_from!r}"
        )
    return KERNEL_SIZE_COLUMNS[size_from]


def kernel_sigma(
    size2, dsize2_dg1, dsize2_dg2, sigma_base: float,
    galaxy_sigma_max: float = GALAXY_SIGMA_MAX,
):
    """Per-source size of the fpfs1 kernel,
    sigma^2 = sigma_base^2 + size2.

    ``sigma_base`` = sqrt(2) sigma_PSF is the kernel of a point source and
    ``size2`` the galaxy's own variance along one axis
    (:func:`galaxy_size2`).  ``size2`` is smoothly capped at
    ``galaxy_sigma_max``^2 and used as it is below 1 / 1.2 of that sigma.
    The cap does not depend on the PSF, so a capped galaxy has the same
    size in every band.  A smooth floor keeps sigma above ``sigma_base``.
    Both have a derivative everywhere, so dsigma/dg
    is that of the size actually used.

    Returns:
        tuple[NDArray, NDArray, NDArray]: ``(sigma, dsigma_dg1,
        dsigma_dg2)`` in arcsec.
    """
    y, slope, _ = _kernel_sigma2(size2, sigma_base, galaxy_sigma_max)
    sigma = np.sqrt(y)
    slope = slope / (2.0 * sigma)
    return (
        sigma,
        np.asarray(dsize2_dg1, dtype=np.float64) * slope,
        np.asarray(dsize2_dg2, dtype=np.float64) * slope,
    )


def _kernel_sigma2(size2, sigma_base: float, galaxy_sigma_max: float):
    """sigma^2 of :func:`kernel_sigma` and its first and second
    derivative with respect to ``size2``."""
    if not (sigma_base > 0.0 and galaxy_sigma_max > 0.0
            and sigma_base**2 + galaxy_sigma_max**2 <= 9.0):
        raise ValueError(
            "the kernel size needs sigma_base > 0, galaxy_sigma_max > 0 and "
            "sigma_base^2 + galaxy_sigma_max^2 <= (3 arcsec)^2, got "
            f"{sigma_base} and {galaxy_sigma_max}"
        )
    s0sq = float(sigma_base) ** 2
    cap = float(galaxy_sigma_max) ** 2
    # cap first, floor last: the floor is then strict
    u, a1, a2 = _smooth_cap(
        np.asarray(size2, dtype=np.float64), _SIZE_CAP_START**2 * cap, cap
    )
    y, b1, b2 = _smooth_max(s0sq + u, s0sq, _SIZE_CLAMP_EPS * s0sq)
    return y, a1 * b1, a2 * b1 + a1**2 * b2


def kernel_sigma2_err(
    detection: NDArray,
    size_from: str,
    sigma_base: float,
    galaxy_sigma_max: float = GALAXY_SIGMA_MAX,
):
    """Uncertainty of the sigma^2 of :func:`kernel_sigma` [arcsec^2] and
    its shear responses, from the uncertainty of the galaxy size in the
    detection catalog.

    Returns:
        NDArray | None: ``(3, nrow)``: value and responses to g1 and g2.
        None for ``"model"``: the uncertainty of the model fit's size is
        not estimated.
    """
    if size_from != "fpfs":
        return None
    size2, du1, du2 = galaxy_size2(detection, size_from)
    err, derr1, derr2 = (
        np.asarray(detection[c], dtype=np.float64)
        for c in KERNEL_SIZE_COLUMNS[size_from][3:]
    )
    _, slope, curv = _kernel_sigma2(size2, sigma_base, galaxy_sigma_max)
    return np.stack([
        slope * err,
        slope * derr1 + curv * du1 * err,
        slope * derr2 + curv * du2 * err,
    ])


@lru_cache(maxsize=256)
def _fpfs_bases(norder: int, npix: int, sigma: float, kmax: float):
    """Shapelet basis for :class:`FpfsTask`, cached across constructions.

    The basis is a pure function of these four arguments, but callers
    (e.g. xlens) construct an ``FpfsTask`` per band per cell, so without
    the cache the 49 Laguerre modes are recomputed thousands of times per
    patch.  The returned arrays are shared between instances and only ever
    read, which the writeable=False flag enforces.
    """
    sfunc, snames = shapelets2d(
        norder=norder, npix=npix, sigma=sigma, kmax=kmax
    )
    bfunc = np.vstack([sfunc])
    # C-contiguous copy: measure_source reads this filter once per source
    # per k-pixel, and the contiguous layout lets the C++ side walk it
    # with a flat pointer instead of strided access.
    bfunc_use = np.ascontiguousarray(np.transpose(bfunc, (1, 2, 0)))
    bfunc.setflags(write=False)
    bfunc_use.setflags(write=False)
    return bfunc, bfunc_use, tuple(snames)


def gauss_kernel_rfft(
    ny: int, nx: int, sigma: float, kmax: float, return_grid: bool = False
):
    """Generate a Gaussian kernel on grids for :func:`numpy.fft.rfft`.

    This function is provided for backwards compatibility with the original
    NumPy implementation but now delegates to the high-performance C++
    extension.
    """

    return _gauss_kernel_rfft(ny, nx, sigma, kmax, return_grid)


def shapelets2d_func(npix: int, norder: int, sigma: float, kmax: float):
    """Generate complex shapelet basis functions in Fourier space.

    Args:
        npix (int): Number of pixels along each axis of the square grid.
        norder (int): Maximum shapelet order.
        sigma (float): Gaussian kernel scale in Fourier-space units
            (``pixel_scale / sigma_arcsec``).
        kmax (float): Truncation radius in Fourier space.

    Returns:
        NDArray: Complex shapelet basis array.
    """

    return _shapelets2d_func(npix, norder, sigma, kmax)


def shapelets2d(norder: int, npix: int, sigma: float, kmax: float):
    """Generate real-valued shapelet basis functions in Fourier space.

    The returned basis contains the modes needed to derive convergence and
    shear responses: M00, M20, M22 (real & imag), M40, M42 (real & imag),
    M44 (real & imag), M60, M64c, M64s.

    Args:
        norder (int): Maximum shapelet order.  Must be 2, 4, or 6: the
            first 4, 9 or all 12 modes of the list above.  Shear
            estimation needs 4 (2nd-order estimator) or 6 (4th-order
            estimator too); see :func:`shapelet_norder`.
        npix (int): Number of pixels along each axis of the square grid.
        sigma (float): Gaussian kernel scale in Fourier-space units.
        kmax (float): Truncation radius in Fourier space.

    Returns:
        tuple[NDArray, list[str]]: A tuple of ``(basis_functions, names)``
        where *basis_functions* has shape ``(nmodes, npix, npix//2+1)``
        and *names* lists the corresponding mode labels.
    """
    name_s = [
        "m00",
        "m20",
        "m22c",
        "m22s",
        "m40",
        "m42c",
        "m42s",
        "m44c",
        "m44s",
        "m60",
        "m64c",
        "m64s",
    ]
    chi = _shapelets2d(npix, sigma, kmax)
    if norder == 6:
        return np.array(chi), name_s
    elif norder == 4:
        return np.array(chi)[0:9], name_s[0:9]
    elif norder == 2:
        return np.array(chi)[0:4], name_s[0:4]
    raise ValueError(f"norder must be 2, 4 or 6, got {norder!r}")


def get_kmax(
    psf_pow: NDArray,
    sigma: float,
    kmax_thres: float = 1e-20,
) -> float:
    """Estimate the truncation radius ``kmax`` for the Gaussian kernel.

    Finds the largest wavenumber at which the product of the Gaussian
    kernel and the PSF power spectrum exceeds *kmax_thres*.

    Args:
        psf_pow (NDArray): PSF power spectrum ``|FFT(psf)|^2``, shape
            ``(npix, npix // 2 + 1)``.
        sigma (float): Gaussian kernel scale in Fourier-space units.
        kmax_thres (float): Threshold below which the kernel is truncated.

    Returns:
        float: Truncation wavenumber in grid units.
    """
    return _get_kmax(psf_pow, sigma, kmax_thres)


def m00_to_flux(
    m00: float | NDArray,
    sigma_shapelets: float,
    sigma_psf: float = -1.0,
):
    """Convert the ``m00`` shapelet coefficient to flux.

    ``m00`` is the PSF-deconvolved image smoothed with a unit Gaussian of
    width ``sigma_shapelets``, read at the source centre.  Seen as a
    reconvolution with a Gaussian PSF of width ``sigma_psf`` followed by
    a Gaussian-aperture flux in the window ``exp(-r^2 / 2 sigma_w^2)``
    with ``sigma_w^2 = sigma_shapelets^2 - sigma_psf^2``, normalised as
    the former Gaussian-aperture fluxes ``flux_gauss0/2`` were
    (``sum(w d) 2 pi sigma_w^2 / sum(w^2)``), the flux is
    ``m00 * 4 * pi * sigma_w^2``.

    Parameters
    ----------
    m00
        Scalar or array of monopole shapelet coefficients.
    sigma_shapelets
        sigma of Gaussian kernel for shapelets, in arcseconds.
    sigma_psf
        Width of the reconvolution PSF in arcseconds; must be smaller
        than ``sigma_shapelets``.  ``<= 0`` (default) is the symmetric
        split ``sigma_psf = sigma_w = sigma_shapelets / sqrt(2)``, for
        which the flux is ``m00 * 2 * pi * sigma_shapelets**2`` (the
        total flux of a point source).

    Returns
    -------
    float | NDArray
        Flux values corresponding to the provided ``m00`` coefficients.
    """

    return _m00_to_flux(m00, sigma_shapelets, sigma_psf)


# Flux-family columns carry the kernel token
# AFTER the observable — the "photoz" order consumed by photoZPipe and the
# xlens merge (flux_{k}, dflux_{k}_dg1, flux_{k}_err, s2n_{k}, ...). Every other
# column (the shapelet moments) keeps the {kernel}_{name} prefix.
_FLUX_PHOTOZ_TEMPLATE = {
    "flux": "flux_{k}",
    "flux_err": "flux_{k}_err",
    "dflux_dg1": "dflux_{k}_dg1",
    "dflux_dg2": "dflux_{k}_dg2",
    "dflux_err_dg1": "dflux_{k}_err_dg1",
    "dflux_err_dg2": "dflux_{k}_err_dg2",
    "s2n": "s2n_{k}",
    "ds2n_dg1": "ds2n_{k}_dg1",
    "ds2n_dg2": "ds2n_{k}_dg2",
}


@lru_cache(maxsize=64)
def _catalog_dtype(
    kernel: str,
    base_column_name: str | None,
    direct: bool = False,
    flux_kernels: tuple = (),
):
    """FINAL output dtype for one kernel's forced catalog.

    Built once per (kernel, band prefix) from the canonical C++ field
    order (``catalog_columns``, or ``direct_catalog_columns`` for the
    per-source kernel size: the same fields plus sigma, dsigma_dg1,
    dsigma_dg2), with the kernel token and band prefix already applied
    -- ForceTask writes straight into it, so the catalog is born with
    the right column names.  ``flux_kernels`` names the extra
    flux-only kernels measured in the same pass: per name the seven
    ``flux_family_columns`` follow, in the photoz token order
    (``flux_gauss1``, ``dflux_gauss1_dg1``, ...).
    """
    columns = _direct_columns if direct else _catalog_columns
    mapping = _kernel_rename_map(columns, kernel)
    prefix = base_column_name or ""
    fields = [(prefix + mapping[name], "<f8") for name in columns]
    for fk in flux_kernels:
        fmap = _kernel_rename_map(_flux_family_columns, fk)
        fields += [
            (prefix + fmap[name], "<f8") for name in _flux_family_columns
        ]
    return np.dtype(fields)


_POSITION_DTYPE = np.dtype([("y", np.float64), ("x", np.float64)])


def _positions(detection):
    """The ('y', 'x') record array ForceTask takes: the detection
    itself when it has exactly those fields, else a copy of them."""
    if detection.dtype == _POSITION_DTYPE:
        return detection
    det = np.zeros(len(detection), dtype=_POSITION_DTYPE)
    det["y"] = detection["y"]
    det["x"] = detection["x"]
    return det


def _measure_kernel_catalog(
    *,
    fpfs_config,
    pixel_scale,
    gal_array,
    noise_array,
    noise2_array,
    detection,
    psf_object,
    psf_array,
    noise_variance,
    fpfs_c0,
    sigma_shapelets,
    kernel,
    base_column_name,
    n_mask_base=None,
    n_mask_base_max=None,
    psf_model=None,
    psf_offset=(0.0, 0.0),
    renoise_mode="rotate",
    renoise_c=0.1,
    renoise_delta=0.01,
    noise_corr=None,
    noise_rotated=True,
    flux_kernels=None,
    psf_delta=None,
    direct=None,
    direct_err=None,
):
    """One kernel's finished forced catalog via the C++ ``ForceTask``.

    Mirrors ``task.Task.process_image``: setup under the GIL (the cached
    shapelet basis, the covariance scalar ``std_m00`` and -- for a
    spatially varying PSF model -- the per-source PSF stamps), then a
    single C++ pass over the sources with the GIL released, writing
    finished rows straight into the final dtype.  Row values are
    bit-identical to the original numpy assembly.

    ``flux_kernels`` is a list of ``(name, sigma)``
    for extra flux-only kernels measured in the same C++ pass -- the
    same transforms of the cutouts, one more basis each -- of which
    only the flux family is kept, converted with
    :func:`m00_to_flux` at ``(sigma, fpfs_config.flux_gauss_sigma_psf)``.
    Their mode-noise scalars come from :meth:`FpfsTask.m00_std_grid`
    over the same total noise spectrum as the kernel's own.

    ``psf_delta`` (native ``psf_model`` only) is an ``(npix, npix)``
    image, the average PSF residual: it is added to every per-source PSF
    stamp, which is then normalised to unit sum, before the deconvolution
    (see :func:`process_image`).

    ``direct`` is the per-source ``(sigma, dsigma_dg1, dsigma_dg2)`` of
    :func:`kernel_sigma`: the basis is then evaluated at every source's
    own size, the flux is the total flux 4 pi (sigma^2 - sigma_PSF^2) m00
    of a Gaussian galaxy with ``sigma_PSF = sigma_shapelets / sqrt(2)``,
    and the rows carry the ``direct_catalog_columns``.  None: every source
    at ``sigma_shapelets``.  ``direct_err`` is the uncertainty of those
    sizes (:func:`kernel_sigma2_err`), which adds to that of the flux.
    """
    ftask = FpfsTask(
        npix=fpfs_config.npix,
        pixel_scale=pixel_scale,
        sigma_shapelets=sigma_shapelets,
        psf_array=psf_array,
        kmax=fpfs_config.kmax,
        kmax_thres=fpfs_config.kmax_thres,
        shape_order=fpfs_config.shape_order,
    )
    klim = 1e10 if ftask.kmax is None else (ftask.kmax / pixel_scale)
    if renoise_mode not in ("rotate", "spectral"):
        raise ValueError(
            f"renoise_mode must be 'rotate' or 'spectral', got {renoise_mode!r}"
        )
    renoise = None
    if klim > 1e9:
        # no finite Fourier cutoff: the white-noise covariance of the
        # plain path (image noise plus the rotated copy)
        kernels = None
        ftask.prepare_covariance(variance=noise_variance)
    else:
        # The RAW noise spectrum of the patch on the stamp grid, from the
        # correlation function (white without one), in BOTH modes.  For
        # Option 2 ("spectral") the kernels symmetrize this raw spectrum
        # in C++ ONCE per call, with the per-cell ``psf_array`` (the same
        # PSF the detection stage used), for the constant-PSF and the
        # native per-source-PSF paths alike: the renoising fields are one
        # fixed realization shared with detection, so only the
        # deconvolution filter chi / p follows the source PSF.  ForceTask
        # applies all three kernels in Fourier space per stamp: the
        # spin-2 filler rho on the second realization noise2_array, the
        # added noise eta_0 and the assigned responses tau_j on
        # noise_array.  The covariance is summed over the total noise
        # spectrum (image noise plus the rotated copy or the symmetrized
        # spectrum plus the added noise).
        spectrum = renoise_mod.make_noise_spectrum(
            fpfs_config.npix,
            pixel_scale,
            float(noise_variance),
            None if noise_corr is None else np.ascontiguousarray(
                noise_corr, dtype=np.float64
            ),
        )
        mode = "rotate"
        if renoise_mode == "spectral" and noise_array is not None:
            if noise2_array is None:
                raise ValueError(
                    "spectral renoising needs a second noise realization "
                    "(noise2_array): the spin-2 filler is built from it"
                )
            mode = "spectral"
            renoise = renoise_mod.Setup(
                c=renoise_c,
                spectra=[spectrum],
                noise_rotated=noise_rotated,
                mode=mode,
                delta=renoise_delta,
            )
        spectral = mode == "spectral"
        kernels = renoise_mod.make_renoise_kernels(
            spectrum, np.ascontiguousarray(psf_array, dtype=np.float64),
            klim, renoise_c, renoise_delta if spectral else 0.0,
            spectral, noise_rotated, mode,
        )
        ftask.prepare_covariance(
            variance=noise_variance,
            renoise_kernels=kernels,
            with_noise_image=noise_array is not None,
        )
    force = _ForceTask(
        fpfs_config.npix,
        pixel_scale,
        sigma_shapelets,
        klim,
        fpfs_c0,
        fpfs_config.sigma_psf if direct is None
        else float(sigma_shapelets) / np.sqrt(2.0),
    )
    if psf_model is not None:
        # Per-source PSFs are drawn NATIVELY inside the C++ ForceTask
        # loop (psf.PerSourcePsf); psf_array is the per-cell /
        # patch-level 2-D stamp and is not used for the deconvolution.
        psf_use = np.ascontiguousarray(psf_array, dtype=np.float64)
    elif isinstance(psf_object, np.ndarray) and psf_object.ndim == 2:
        psf_use = np.ascontiguousarray(psf_object, dtype=np.float64)
    else:
        raise ValueError(
            "Python-side per-source PSF drawing has been removed: pass "
            "a native psf_model (a psf.PerSourcePsf, or a BasePsf "
            "exposing .native_model), or a single 2-D per-cell PSF "
            "stamp."
        )
    eff_mask = (
        None if n_mask_base is None
        else np.ascontiguousarray(n_mask_base, dtype=np.float32)
    )
    flux_names, flux_filters, flux_sigmas, flux_std = (), [], [], []
    if flux_kernels:
        flux_names = tuple(str(n) for n, _ in flux_kernels)
        flux_sigmas = [float(sg) for _, sg in flux_kernels]
        bases = [
            _fpfs_bases(
                ftask.norder, fpfs_config.npix,
                float(pixel_scale / sg), float(ftask.kmax),
            )
            for sg in flux_sigmas
        ]
        flux_filters = [b[1] for b in bases]
        flux_std = [
            float(v) for v in ftask.m00_std_grid(
                tuple(b[0][0] for b in bases),
                variance=noise_variance,
                renoise_kernels=kernels,
                with_noise_image=noise_array is not None,
            )
        ]
    common = dict(
        gal_array=gal_array,
        psf_array=psf_use,
        det=_positions(detection),
        out_dtype=_catalog_dtype(
            kernel, base_column_name, direct is not None, flux_names
        ),
        noise_array=noise_array,
        noise2_array=(
            None if renoise is None else np.asarray(
                noise2_array, dtype=np.float32
            )
        ),
        n_mask_base=eff_mask,
        n_mask_base_max=n_mask_base_max,
        psf_model=psf_model,
        psf_offset_x=float(psf_offset[0]),
        psf_offset_y=float(psf_offset[1]),
        renoise=renoise,
        flux_filters=flux_filters,
        flux_std_m00=flux_std,
        flux_sigmas=flux_sigmas,
        flux_sigma_psf=float(fpfs_config.flux_gauss_sigma_psf),
    )
    if psf_delta is not None:
        common.update(psf_delta=psf_delta)
    if direct is not None:
        sigma, dsigma_dg1, dsigma_dg2 = (
            np.ascontiguousarray(v, dtype=np.float64) for v in direct
        )
        return force.process_image_direct(
            ncol=ftask.ncol,
            sigma=sigma,
            dsigma_dg1=dsigma_dg1,
            dsigma_dg2=dsigma_dg2,
            sigma2_err=direct_err,
            noise_weight=np.ascontiguousarray(
                ftask.total_noise_weight(
                    variance=noise_variance,
                    renoise_kernels=kernels,
                    with_noise_image=noise_array is not None,
                ),
                dtype=np.float64,
            ),
            **common,
        )
    return force.process_image(
        filter_image=ftask.bfunc_use,
        std_m00=float(ftask.std_m00),
        **common,
    )


def _kernel_rename_map(names, kernel):
    """Build the per-kernel field-rename map.

    Flux-family columns take the photoz token order (``flux_{kernel}``,
    ``dflux_{kernel}_dg1``, ``flux_{kernel}_err``, ``s2n_{kernel}``, ...); every
    other column keeps the ``{kernel}_{name}`` prefix.
    """
    out = {}
    for name in names:
        tmpl = _FLUX_PHOTOZ_TEMPLATE.get(name)
        out[name] = tmpl.format(k=kernel) if tmpl else f"{kernel}_{name}"
    return out


class FpfsTask:
    """FPFS measurement task for shapelet-based galaxy shape measurement.

    Prepares the shapelet basis functions, then measures galaxy shapes at
    detected positions via PSF-deconvolved Fourier-space filtering.
    Source DETECTION is not done here: all detection goes through the
    AnaCal detector (``anacal.task.Task`` / ``detector.h``), and the
    resulting catalog is passed in as ``det``.  Call
    :meth:`prepare_covariance` before reading ``std_m00`` / ``std_modes``.

    Args:
        npix (int): Number of pixels per side of a postage stamp.
        pixel_scale (float): Pixel scale in arcseconds.
        sigma_shapelets (float): Shapelet Gaussian kernel size in arcseconds.
            Must be less than 3.0.
        kmax (float | None): Maximum wavenumber for Fourier-space truncation.
            If ``None``, estimated automatically from the PSF.
        psf_array (NDArray | None): Average PSF image of shape
            ``(npix, npix)``, centred on pixel ``(npix // 2, npix // 2)``
            (0-based): that pixel is shifted to the FFT origin, so for even
            ``npix`` the centre is half a pixel off the geometric middle
            (GalSim draws there only after ``.shift(0.5 * scale,
            0.5 * scale)``), and a PSF centred elsewhere shifts the
            deconvolved image by the same amount.  Defaults to a delta
            function at that pixel.
        kmax_thres (float): Threshold for automatic ``kmax`` estimation.
        shape_order (int): Order of the shear estimator the basis must
            serve: 2 measures the 9 modes through m44 (e and its
            response, the trace-size response dm20/dg), 4 the 12 modes
            through m64 (q and its response as well).  See
            :func:`shapelet_norder`.
    """

    def __init__(
        self,
        *,
        npix: int,
        pixel_scale: float,
        sigma_shapelets: float,
        kmax: float | None = None,
        psf_array: NDArray | None = None,
        kmax_thres: float = 1e-20,
        shape_order: int = SHAPE_ORDER_DEFAULT,
    ) -> None:
        self.npix = npix
        self.shape_order = int(shape_order)
        self.norder = shapelet_norder(shape_order)

        self.sigma_shapelets = sigma_shapelets
        if self.sigma_shapelets > 3.0:
            raise ValueError("sigma_shapelets should be < 3 arcsec")

        self.pixel_scale = pixel_scale
        self._dk = 2.0 * np.pi / self.npix

        self.sigmaf = float(self.pixel_scale / self.sigma_shapelets)
        if psf_array is None:
            psf_array = np.zeros((npix, npix))
            psf_array[npix // 2, npix // 2] = 1
        else:
            if not psf_array.shape == (npix, npix):
                raise ValueError("psf arry has a wrong shape")

        psf_f = np.fft.rfft2(psf_array)
        self.psf_array = psf_array
        self.psf_pow = (np.abs(psf_f) ** 2.0).astype(np.float64)
        if kmax is None:
            assert psf_array is not None
            self.kmax = (
                get_kmax(
                    psf_pow=self.psf_pow,
                    sigma=self.sigmaf / np.sqrt(2.0),
                    kmax_thres=kmax_thres,
                )
                * self._dk
            )
        else:
            self.kmax = kmax

        self.prepare_fpfs_bases()
        klim = 1e10 if self.kmax is None else (self.kmax / self.pixel_scale)
        self.mtask = FpfsImage(
            nx=self.npix,
            ny=self.npix,
            scale=self.pixel_scale,
            sigma_arcsec=self.sigma_shapelets,
            klim=klim,
            psf_array=self.psf_array,
            use_estimate=True,
        )

        return

    def prepare_fpfs_bases(self):
        """Prepare the FPFS shapelet bases (cached, see _fpfs_bases)."""

        self.bfunc, self.bfunc_use, snames = _fpfs_bases(
            self.norder,
            self.npix,
            float(self.sigmaf),
            float(self.kmax),
        )
        self.colnames = list(snames)
        self.ncol = len(self.colnames)
        self.dtype = [(name, "f8") for name in self.colnames]
        self.di = {
            element: index for index, element in enumerate(self.colnames)
        }
        return

    def calculate_covariance(
        self,
        variance: float,
        psf_pow: NDArray,
        noise_pf: NDArray | None = None,
        ratio: NDArray | None = None,
    ):
        """Calculate covariance of measurement error for a single PSF.

        This computes the covariance matrix of FPFS measurement modes
        due to image noise, for a given PSF power spectrum. Unlike
        :meth:`prepare_covariance`, this does **not** double the variance.

        Args:
            variance (float): noise variance per pixel
            psf_pow (NDArray): PSF power spectrum |FFT(psf)|^2,
                shape ``(npix, npix // 2 + 1)``
            noise_pf (NDArray | None): noise power spectrum [default: None]
            ratio (NDArray | None): optional multiplier of the deconvolved
                noise spectrum, half-plane ``(npix, npix // 2 + 1)``
                (the spectral renoising's S^d_sym / S^d)

        Returns:
            NDArray: covariance matrix of shape ``(ncol, ncol)``
        """
        if noise_pf is not None:
            if noise_pf.shape == (self.npix, self.npix // 2 + 1):
                noise_pf = np.array(noise_pf, dtype=np.float64)
            elif noise_pf.shape == (self.npix, self.npix):
                noise_pf = np.fft.ifftshift(noise_pf)
                noise_pf = np.array(
                    noise_pf[:, : self.npix // 2 + 1], dtype=np.float64
                )
            else:
                raise ValueError("noise power not in correct shape")
        else:
            ss = (self.npix, self.npix // 2 + 1)
            noise_pf = np.ones(ss)
        norm_factor = variance * self.npix**2.0 / noise_pf[0, 0]
        noise_pf = noise_pf * norm_factor

        img_obj = Image(nx=self.npix, ny=self.npix, scale=self.pixel_scale)
        img_obj.set_f(noise_pf)
        img_obj.deconvolve(
            psf_image=psf_pow,
            klim=self.kmax / self.pixel_scale,
        )
        noise_pf_deconv = img_obj.draw_f().real
        del img_obj
        if ratio is not None:
            noise_pf_deconv = noise_pf_deconv * ratio

        _w = np.ones(psf_pow.shape) * 2.0
        _w[:, 0] = 1.0
        _w[:, -1] = 1.0
        cov_elems = (
            np.tensordot(
                self.bfunc * (_w * noise_pf_deconv)[np.newaxis, :, :],
                np.conjugate(self.bfunc),
                axes=((1, 2), (1, 2)),
            ).real
            / self.pixel_scale**4.0
        )
        return cov_elems

    def _noise_weight(
        self,
        variance: float,
        psf_pow: NDArray,
        noise_pf: NDArray | None = None,
        ratio: NDArray | None = None,
    ) -> NDArray:
        """The deconvolved noise power times the half-plane weights,
        as :meth:`calculate_covariance` forms it: the covariance of two
        modes a, b is ``sum(a * weight * conj(b)).real / scale^4``."""
        if noise_pf is not None:
            if noise_pf.shape == (self.npix, self.npix // 2 + 1):
                noise_pf = np.array(noise_pf, dtype=np.float64)
            elif noise_pf.shape == (self.npix, self.npix):
                noise_pf = np.fft.ifftshift(noise_pf)
                noise_pf = np.array(
                    noise_pf[:, : self.npix // 2 + 1], dtype=np.float64
                )
            else:
                raise ValueError("noise power not in correct shape")
        else:
            ss = (self.npix, self.npix // 2 + 1)
            noise_pf = np.ones(ss)
        norm_factor = variance * self.npix**2.0 / noise_pf[0, 0]
        noise_pf = noise_pf * norm_factor

        img_obj = Image(nx=self.npix, ny=self.npix, scale=self.pixel_scale)
        img_obj.set_f(noise_pf)
        img_obj.deconvolve(
            psf_image=psf_pow,
            klim=self.kmax / self.pixel_scale,
        )
        noise_pf_deconv = img_obj.draw_f().real
        del img_obj
        if ratio is not None:
            noise_pf_deconv = noise_pf_deconv * ratio
        _w = np.ones(psf_pow.shape) * 2.0
        _w[:, 0] = 1.0
        _w[:, -1] = 1.0
        return _w * noise_pf_deconv

    def total_noise_weight(
        self,
        variance: float,
        noise_pf: NDArray | None = None,
        renoise_kernels=None,
        with_noise_image: bool = True,
    ) -> NDArray:
        """The total deconvolved noise power times the real-FFT
        half-plane weights, ``(npix, npix // 2 + 1)``, over the same
        total noise spectrum :meth:`prepare_covariance` uses with the
        same arguments: the covariance of two modes with basis functions
        a, b is ``sum(a * weight * conj(b)).real / pixel_scale**4``."""
        if renoise_kernels is not None:
            rk = renoise_kernels
            sd = np.asarray(rk.Sd0)
            total = (
                np.asarray(renoise_mod.total_spectrum(rk))
                if with_noise_image else np.asarray(rk.Sd)
            )
            ratio = np.where(
                sd > 0, total / np.where(sd > 0, sd, 1.0), 1.0
            )
            weight = self._noise_weight(
                variance, self.psf_pow, noise_pf, ratio
            )
        else:
            weight = self._noise_weight(variance, self.psf_pow, noise_pf)
            noise_pf_rot = (
                None if noise_pf is None else self._rotate_noise_pf(noise_pf)
            )
            weight = weight + self._noise_weight(
                variance, self._rotate_rfft_pow(self.psf_pow), noise_pf_rot
            )
        return weight

    def m00_std_grid(
        self,
        b00_list,
        variance: float,
        noise_pf: NDArray | None = None,
        renoise_kernels=None,
        with_noise_image: bool = True,
    ) -> NDArray:
        """Mode-noise scalar ``std_m00`` for a list of m00 basis
        functions (those of the extra flux kernels), over the same total
        noise spectrum :meth:`prepare_covariance` uses
        with the same arguments.  The basis of this task is not used.
        """
        weight = self.total_noise_weight(
            variance, noise_pf, renoise_kernels, with_noise_image
        )
        out = np.empty(len(b00_list), dtype=np.float64)
        for i, b00 in enumerate(b00_list):
            var00 = np.sum(b00 * weight * np.conjugate(b00)).real
            out[i] = np.sqrt(var00 / self.pixel_scale**4.0)
        return out

    def _rotate_rfft_pow(self, pf: NDArray) -> NDArray:
        """Rotate a power spectrum in rfft format 90 degrees CW around DC.

        CW 90-degree rotation: ``P_rot[j, i] = P[(N-i)%N, j]``
        in unshifted FFT format.

        Args:
            pf (NDArray): power spectrum in rfft format ``(npix, npix//2+1)``

        Returns:
            NDArray: rotated power spectrum in rfft format.
        """
        n = self.npix
        nhalf = n // 2 + 1
        # Reconstruct full (n, n) spectrum using Hermitian symmetry
        full = np.empty((n, n), dtype=np.float64)
        full[:, :nhalf] = pf
        full[0, nhalf:] = pf[0, nhalf - 2 : 0 : -1]
        full[1:, nhalf:] = pf[-1:0:-1, nhalf - 2 : 0 : -1]
        # CW 90-degree rotation around DC at (0, 0)
        col_src = (n - np.arange(n)) % n
        rotated = full[col_src, :].T
        return rotated[:, :nhalf].astype(np.float64).copy()

    def _rotate_noise_pf(self, noise_pf: NDArray) -> NDArray:
        """Rotate noise power spectrum 90 degrees CW in Fourier space.

        Accepts noise_pf in either full fftshifted ``(npix, npix)`` or
        rfft ``(npix, npix//2+1)`` format, converts to rfft, and delegates
        to :meth:`_rotate_rfft_pow`.

        Args:
            noise_pf (NDArray): noise power spectrum.

        Returns:
            NDArray: rotated noise power spectrum in rfft format.
        """
        n = self.npix
        nhalf = n // 2 + 1
        if noise_pf.shape == (n, nhalf):
            pf = np.array(noise_pf, dtype=np.float64)
        elif noise_pf.shape == (n, n):
            pf = np.fft.ifftshift(noise_pf)
            pf = np.array(pf[:, :nhalf], dtype=np.float64)
        else:
            raise ValueError("noise power not in correct shape")
        return self._rotate_rfft_pow(pf)

    def prepare_covariance(
        self,
        variance: float,
        noise_pf: NDArray | None = None,
        renoise_kernels=None,
        with_noise_image: bool = True,
    ):
        """Estimate covariance of measurement error.

        The total covariance accounts for noise from both the galaxy image
        measurement and the rotated noise image used for noise bias
        subtraction. It is the sum of :meth:`calculate_covariance` called
        with the original PSF and with the PSF rotated 90 degrees CW
        in Fourier space (matching the C++ ``rotate90_f``).

        Args:
            variance (float): noise variance per pixel
            noise_pf (NDArray | None): noise power spectrum [default: None]

        With ``renoise_kernels`` (anacal.renoise.RenoiseKernels on the
        stamp grid, built from the patch noise spectrum) the covariance is
        summed over the kernels' total noise spectrum instead: image
        noise plus the rotated copy (mode "rotate") or (1 + c) S^d_sym,
        the symmetrized image noise plus the added noise (mode
        "spectral"); with ``with_noise_image=False`` (no pure-noise
        image) the image noise alone.

        Returns:
            NDArray: covariance matrix of shape ``(ncol, ncol)``
        """
        if renoise_kernels is not None:
            # relative to the white noise of the raw variance (what the
            # plain path integrates): the total spectrum of the kernels
            rk = renoise_kernels
            sd = np.asarray(rk.Sd0)
            total = (
                np.asarray(renoise_mod.total_spectrum(rk))
                if with_noise_image else np.asarray(rk.Sd)
            )
            ratio = np.where(
                sd > 0, total / np.where(sd > 0, sd, 1.0), 1.0
            )
            cov_elems = self.calculate_covariance(
                variance=variance,
                psf_pow=self.psf_pow,
                noise_pf=noise_pf,
                ratio=ratio,
            )
            self.std_modes = np.sqrt(np.diagonal(cov_elems))
            self.std_m00 = self.std_modes[self.di["m00"]]
            return cov_elems
        # Covariance from the galaxy image measurement (original PSF)
        cov_elems = self.calculate_covariance(
            variance=variance,
            psf_pow=self.psf_pow,
            noise_pf=noise_pf,
        )

        # Covariance from the rotated noise measurement.
        # The C++ code rotates the PSF in Fourier space (rotate90_f)
        # before deconvolution. The noise power spectrum is also rotated
        # (matching xlens's rotate_noise_corr for correlated noise).
        # Both use CW 90-degree rotation around DC at (0, 0).
        psf_rot_pow = self._rotate_rfft_pow(self.psf_pow)
        if noise_pf is not None:
            noise_pf_rot = self._rotate_noise_pf(noise_pf)
        else:
            noise_pf_rot = None
        cov_elems = cov_elems + self.calculate_covariance(
            variance=variance,
            psf_pow=psf_rot_pow,
            noise_pf=noise_pf_rot,
        )

        self.std_modes = np.sqrt(np.diagonal(cov_elems))
        self.std_m00 = self.std_modes[self.di["m00"]]
        return cov_elems

    def run_psf_array(
        self,
        *,
        gal_array: NDArray,
        psf_array: NDArray,
        det: NDArray | None = None,
        noise_array: NDArray | None = None,
    ) -> tuple[NDArray, NDArray | None]:
        """Measure galaxy shapes using a spatially constant PSF image.

        Args:
            gal_array (NDArray): Galaxy image array.
            psf_array (NDArray): PSF image of shape ``(npix, npix)``,
                centred on pixel ``(npix // 2, npix // 2)`` (0-based).
            det (NDArray | None): Detection catalog with ``('y', 'x')``
                columns.
            noise_array (NDArray | None): Pure noise image for noise-bias
                subtraction.

        Returns:
            tuple[NDArray, NDArray | None]: ``(src_g, src_n)`` where
            *src_g* is the source measurement array (noise-bias corrected
            when *noise_array* is given) and *src_n* is the noise
            measurement array (or ``None``).
        """
        # self.logger.warning("Input PSF is array")
        src_g = self.mtask.measure_source(
            gal_array=gal_array,
            filter_image=self.bfunc_use,
            psf_array=psf_array,
            det=det,
            do_rotate=False,
        )
        if noise_array is not None:
            src_n = self.mtask.measure_source(
                gal_array=noise_array,
                filter_image=self.bfunc_use,
                psf_array=psf_array,
                det=det,
                do_rotate=True,
            )
            src_g = src_g + src_n
        else:
            src_n = None
        return src_g, src_n

    def run_psf_python(
        self,
        gal_array: NDArray,
        psf_obj: BasePsf,
        det: NDArray,
        noise_array: NDArray | None = None,
    ) -> tuple[NDArray, NDArray | None]:
        """Measure galaxy shapes using a spatially varying PSF model.

        Evaluates the PSF at each detected position via *psf_obj.draw()*
        and measures shapelet modes per object.

        Args:
            gal_array (NDArray): Galaxy image array.
            psf_obj (BasePsf): Spatially varying PSF model.
            det (NDArray): Detection catalog with ``('y', 'x')`` columns.
            noise_array (NDArray | None): Pure noise image for noise-bias
                subtraction.

        Returns:
            tuple[NDArray, NDArray | None]: ``(src_g, src_n)`` — see
            :meth:`run_psf_array`.
        """
        # self.logger.warning("Input PSF is python object")
        src_g = []
        src_n = []
        for _d in det:
            this_psf_array = psf_obj.draw(x=_d["x"], y=_d["y"])
            srow = self.mtask.measure_source_at(
                gal_array=gal_array,
                filter_image=self.bfunc_use,
                psf_array=this_psf_array,
                y=_d["y"],
                x=_d["x"],
                do_rotate=False,
            )
            if noise_array is not None:
                nrow = self.mtask.measure_source_at(
                    gal_array=noise_array,
                    filter_image=self.bfunc_use,
                    psf_array=this_psf_array,
                    y=_d["y"],
                    x=_d["x"],
                    do_rotate=True,
                )
                srow = srow + nrow
                src_n.append(nrow)
            src_g.append(srow)
        if len(src_n) == 0:
            src_n = None
        else:
            assert len(src_n) == len(src_g)
            src_n = np.array(src_n)
        src_g = np.array(src_g)
        return src_g, src_n


    def run(
        self,
        gal_array: NDArray,
        psf: BasePsf | NDArray,
        det: NDArray | None = None,
        noise_array: NDArray | None = None,
    ):
        """Measure FPFS shapelet modes at detected positions.

        Dispatches to :meth:`run_psf_array` or :meth:`run_psf_python`
        depending on whether *psf* is an array or a :class:`BasePsf`
        object.

        Args:
            gal_array (NDArray): Galaxy image array.
            psf (BasePsf | NDArray): PSF image ``(npix, npix)`` or a
                spatially varying :class:`BasePsf` model.
            det (NDArray | None): Detection catalog with ``('y', 'x')``
                columns.  Required when *psf* is a :class:`BasePsf`.
            noise_array (NDArray | None): Pure noise image for noise-bias
                subtraction.

        Returns:
            dict: ``{"data": src_g, "noise": src_n}`` where *src_g* is
            a structured array of FPFS mode measurements and *src_n* is
            the corresponding noise measurements (or ``None``).
        """
        if isinstance(psf, np.ndarray):
            src_g, src_n = self.run_psf_array(
                gal_array=gal_array,
                psf_array=psf,
                noise_array=noise_array,
                det=det,
            )
        elif isinstance(psf, BasePsf):
            assert det is not None
            # For the case PSF is a Python object
            src_g, src_n = self.run_psf_python(
                gal_array=gal_array,
                psf_obj=psf,
                noise_array=noise_array,
                det=det,
            )
        else:
            raise RuntimeError("psf does not have a correct type")
        src_g = rfn.unstructured_to_structured(
            arr=src_g,
            dtype=self.dtype,
        )
        if src_n is not None:
            src_n = rfn.unstructured_to_structured(arr=src_n, dtype=self.dtype)

        return {
            "data": src_g,
            "noise": src_n,
        }


@dataclass
class FpfsConfig:
    """Configuration parameters for the FPFS measurement pipeline.

    FPFS only MEASURES here: detection (and the detection/selection
    weight) lives in the AnaCal detector (``anacal.task.Task`` /
    ``detector.h``), so this config carries no detection thresholds.

    ``c0`` is specified in units that assume a magnitude zero-point of
    ``THRESHOLD_REF_MAG_ZERO`` (the fixed AB nanojansky zeropoint that the
    measurement normalizes every image onto).  It is rescaled internally
    by :func:`process_image` to match the actual zero-point, which is a
    no-op on that path.
    """

    npix: int = 64
    """size of the stamp before Fourier Transform"""

    kmax_thres: float = 1e-12
    """The threshold used to define the upper limit of k we use in Fourier
    space."""

    kmax: float | None = _KLIM_PIX
    """Upper limit of k in Fourier space, in 1 / pixel (``klim`` in
    1 / arcsec is ``kmax / pixel_scale``).  The default is the cutoff of
    the detection / measurement Task (``anacal.task.KLIM_PIX``), so that
    both stages measure the same Fourier modes; None estimates it from
    the PSF with ``kmax_thres`` instead."""

    sigma_shapelets1: float = -1
    """Smoothing scale of the first shapelet kernel.  REQUIRED (> 0) for
    shear estimation."""

    sigma_shapelets2: float = -1
    """Smoothing scale of the second shapelet kernel (optional; <= 0
    disables it)."""

    sigma_psf: float = -1
    """Reconvolution PSF width [arcsec] of the m00 -> flux conversion
    (:func:`m00_to_flux`): every kernel's flux is the Gaussian-aperture
    flux of the deconvolved image reconvolved with this Gaussian, in
    the window sqrt(sigma_kernel^2 - sigma_psf^2), normalised as the
    former ``flux_gauss`` columns were, ``flux = m00 * 4 pi
    sigma_w^2``.  Must be smaller than every kernel size in use
    (sigma_shapelets1/2).  <= 0 is the symmetric
    split sigma_psf = sigma_kernel / sqrt(2) with ``flux = m00 * 2 pi
    sigma_kernel^2``, the total flux of a point source."""

    c0: float = 30.0
    """Weighting parameter for m00 for ellipticity definition (flux scale,
    at THRESHOLD_REF_MAG_ZERO)."""

    flux_gauss_sigmas: tuple = (0.4 * 2.0**0.5, 0.70)
    """Kernel sizes [arcsec] of the extra flux-only kernels measured in
    the fpfs1 pass: the i-th gives the family ``flux_gauss{i+1}``,
    ``dflux_gauss{i+1}_dg{1,2}``, ``flux_gauss{i+1}_err``,
    ``s2n_gauss{i+1}``, ``ds2n_gauss{i+1}_dg{1,2}`` -- the flux family a
    fixed kernel of that size would give with
    ``sigma_psf = flux_gauss_sigma_psf``, i.e. the Gaussian-aperture
    flux in the window sqrt(sigma^2 - sigma_psf^2) of the image
    reconvolved with sigma_psf (``m00_to_flux``).  The first default,
    ``flux_gauss_sigma_psf * sqrt(2)`` = 0.566, is the symmetric split
    (window = PSF), for which a point source reads its total flux.
    Empty disables them."""

    flux_gauss_sigma_psf: float = 0.4
    """Reconvolution PSF width [arcsec] of the ``flux_gauss`` flux
    conversion; must be smaller than every ``flux_gauss_sigmas``."""

    kernel_size_from: str = "psf"
    """Where the size of the fpfs1 kernel comes from:

    - ``"psf"``: every source is measured with ``sigma_shapelets1``;
    - ``"fpfs"``: sigma^2 = sigma_shapelets1^2 + sigma_g^2 per source, with
      sigma_g^2 the galaxy size from the FPFS moments of the detection
      stage (``fpfs_size2`` of the detection catalog);
    - ``"model"``: the same with sigma_g^2 = (mxx + myy) / 2 of the
      detection stage's Gaussian model fit.

    For the last two ``sigma_shapelets1`` must be sqrt(2) x the PSF width
    (the kernel of a point source), the detection must carry the columns
    ``KERNEL_SIZE_COLUMNS``, the size's shear response enters every
    response, ``flux_fpfs1`` is the total flux of a Gaussian galaxy of
    that size, 4 pi (sigma^2 - sigma_shapelets1^2 / 2) m00, and the
    columns ``fpfs1_sigma``, ``fpfs1_dsigma_dg{1,2}`` are added.
    For ``"fpfs"`` ``flux_fpfs1_err`` includes the noise of the size
    (``fpfs_size2_err``), without its covariance with the flux, and
    ``dflux_fpfs1_err_dg{1,2}`` is its shear response.  For ``"model"``
    the size's noise is not known: ``flux_fpfs1_err`` is the uncertainty
    at the given size and its response is set to zero."""

    galaxy_sigma_max: float = GALAXY_SIGMA_MAX
    """Smooth cap [arcsec] of the galaxy size sigma_g added to the PSF's in
    the per-source kernel; sizes below 1 / 1.2 of it (1 arcsec by default)
    are used as they are.  It does not depend on the PSF: give every band
    the same value.  The widest kernel must stay below 3 arcsec."""

    shape_order: int = SHAPE_ORDER_DEFAULT
    """Order of the shear estimator: 2 measures the 9 shapelet modes
    through m44, enough for e = m22 / (m00 + c0) with its response and
    for the trace-size response dm20/dg = -sqrt(6) m42; the 4th-order
    columns q1, q2, dq*_dg* and dm42*_dg* are then NaN (m42c/s
    themselves are measured).  4 measures the 12 modes through m64 and
    fills q = m42 / (m00 + c0) and its response too.  The catalog
    columns are the same either way."""


def _rename_linear_fields(
    arr: np.ndarray,
    *,
    prefix: str,
    is_noise: bool,
    base_column_name: str | None,
) -> np.ndarray | None:
    """Rename structured-array fields for linear modes.

    - data*:   <name> -> f"{prefix}{name}"
    - noise*:  mXX... -> nXX..., then -> f"{prefix}{nXX...}"
    """
    if arr is None:
        return arr
    if arr.dtype.names is None:
        raise TypeError("Expected a structured array (names is None).")

    mapping: dict[str, str] = {}
    for name in arr.dtype.names:
        new = name
        if is_noise:
            if name.startswith("m"):
                new = "n" + name[1:]
            elif name.startswith("dv"):
                new = "du" + name[2:]
            elif name.startswith("v"):
                new = "u" + name[1:]
        if base_column_name is None:
            mapping[name] = prefix + new
        else:
            mapping[name] = base_column_name + prefix + new
    return rfn.rename_fields(arr, mapping)


def process_image(
    *,
    fpfs_config: FpfsConfig,
    pixel_scale: float,
    noise_variance: float,
    mag_zero: float,
    gal_array: NDArray,
    psf_array: NDArray,
    noise_array: NDArray | None = None,
    noise2_array: NDArray | None = None,
    mask_array: NDArray | None = None,
    detection: NDArray | None = None,
    psf_object: BasePsf | None | NDArray = None,
    base_column_name: str | None = None,
    n_mask_base: NDArray | None = None,
    n_mask_base_max: float | None = None,
    psf_model=None,
    psf_offset: tuple = (0.0, 0.0),
    renoise_mode: str = "rotate",
    renoise_c: float = 0.1,
    renoise_delta: float = 0.01,
    noise_corr: NDArray | None = None,
    noise_rotated: bool = True,
    psf_correction: NDArray | None = None,
    **kwargs,
):
    """Run the full FPFS measurement pipeline on an exposure.

    Measures shapelet modes at the given detected positions with the
    ``sigma_shapelets1`` kernel (required) and, when set, the
    ``sigma_shapelets2`` kernel, applies the non-linear shear estimators,
    and returns a structured catalogue.  Detection is NOT done here: all
    detection goes through the AnaCal detector (``anacal.task.Task`` /
    ``detector.h``), and its catalogue must be supplied via
    ``detection``.

    Args:
        fpfs_config (FpfsConfig): Configuration object holding all
            tuneable FPFS parameters.
        pixel_scale (float): Pixel scale in arcseconds.
        noise_variance (float): Variance of image noise per pixel.
        mag_zero (float): Magnitude zero-point of the exposure.
        gal_array (NDArray): Galaxy exposure array.
        psf_array (NDArray): Average PSF image of shape ``(npix, npix)``,
            centred on pixel ``(npix // 2, npix // 2)`` (0-based); see
            ``FpfsTask``.
        noise_array (NDArray | None): Pure noise array for noise-bias
            subtraction.
        noise2_array (NDArray | None): second, independent noise
            realization eps'' with the same correlation properties
            (spectral renoising only): the spin-2 filler rho * eps'' is
            applied in Fourier space per stamp.
        mask_array (NDArray | None): Mask array (1 for masked pixels).
        detection (NDArray): Pre-computed detection catalogue with
            ``('y', 'x')`` columns (pixel positions), e.g. converted from
            the ``x1_det``/``x2_det`` columns of an ``anacal.task.Task``
            detection.  Required.
        psf_object (BasePsf | None | NDArray): Spatially varying PSF
            model.  Falls back to *psf_array* when ``None``.
        base_column_name (str | None): Optional prefix prepended to
            every output column name.
        renoise_mode (str): noise-bias correction with ``noise_array``:
            ``"rotate"`` (the 90-degree-rotated noise copy, Option 1) or
            ``"spectral"`` (minimal-variance renoising with the spin-2
            filler and the assigned response, Option 2).  Must be the
            same as the detection stage's.
        renoise_c (float): spectral renoising, added-noise fraction.
        renoise_delta (float): spectral renoising, smoothing of the
            spectrum maximum.
        noise_corr (NDArray | None): the (unrotated) noise correlation
            function of the patch, for the spectral renoising; None is
            white noise.
        noise_rotated (bool): whether ``noise_array`` was drawn from the
            90-degree-rotated correlation function (xlens convention).
            ``noise2_array`` is never rotated: the filler must carry the
            image noise's own correlation.
        psf_correction (NDArray | None): average PSF residual, an
            odd-sized image centred on its middle pixel, in units of the
            PSF flux.  The corrected PSF of every source is
            ``PSF + psf_correction``, normalised to unit sum, on the
            native per-source PSF (``psf_model``).  Every FPFS kernel --
            fpfs1 (shapes and ``flux_fpfs1`` / ``s2n_fpfs1``) and fpfs2
            -- is measured with it; the Gaussian-aperture fluxes
            (``flux_gauss*`` and their derivatives and errors) are
            measured on the uncorrected PSF.  The image is added centred
            on the stamp's centre pixel with no sub-pixel shift, which is
            right only when the per-source PSF is drawn at a pixel centre
            (anacal detections are); sources at fractional positions
            would need it shifted with the PSF.

    Returns:
        NDArray: Structured FPFS catalogue (``catalog_columns`` per
        kernel, same layout for both ``fpfs_config.shape_order``; at
        order 2 the 4th-order estimator columns ``q1``, ``q2``,
        ``dq*_dg*`` and ``dm42*_dg*`` are NaN).  With a
        galaxy-sized kernel (``fpfs_config.kernel_size_from``) the fpfs1
        kernel has the ``direct_catalog_columns``: also ``fpfs1_sigma``
        and ``fpfs1_dsigma_dg{1,2}``.
    """
    # The flux-scale ellipticity weight c0 is defined at
    # THRESHOLD_REF_MAG_ZERO -- the fixed AB nanojansky zeropoint that the
    # measurement normalizes every image onto -- so this ratio is exactly
    # 1.0 on that path.  It only bites for callers feeding an image on its
    # native zeropoint (e.g. Euclid VIS MAGZERO=24.6).
    ratio = 10 ** ((mag_zero - THRESHOLD_REF_MAG_ZERO) / 2.5)
    fpfs_c0 = fpfs_config.c0 * ratio

    if psf_object is None:
        psf_object = psf_array
    if psf_model is None and psf_object is not None:
        # BasePsf adapters carrying a native handle (NativeCoaddPsf,
        # GridPsf): per-source drawing happens in C++, never in Python.
        # ``native_model`` is a property that BUILDS the model, so it is
        # fetched explicitly rather than probed with hasattr(), which
        # would swallow a real construction error and then fail later
        # with a misleading "no per-source PSF" message.
        psf_model = getattr(type(psf_object), "native_model", None)
        if psf_model is not None:
            psf_model = psf_object.native_model
            psf_offset = (
                float(getattr(psf_object, "x_min", 0.0)),
                float(getattr(psf_object, "y_min", 0.0)),
            )

    if detection is None:
        raise ValueError(
            "process_image requires a detection catalogue: run detection "
            "with the AnaCal detector (anacal.task.Task / detector.h) and "
            "pass its positions as a structured array with ('y', 'x') "
            "columns."
        )
    names = detection.dtype.names or ()
    if ("y" not in names) or ("x" not in names):
        raise ValueError(
            "detection needs ('y', 'x') pixel columns (plus the columns "
            "KERNEL_SIZE_COLUMNS of kernel_size_from)"
        )
    if n_mask_base is not None:
        if len(n_mask_base) != len(detection):
            raise ValueError(
                "n_mask_base must hold one value per detection"
            )
        if psf_model is not None and (
            n_mask_base.dtype != np.float32
            or not n_mask_base.flags["C_CONTIGUOUS"]
        ):
            # With a per-source PSF model the C++ writes the 1.0
            # sentinel INTO this array; anything that needs converting
            # would be written to a temporary and silently lost.
            raise ValueError(
                "n_mask_base must be a C-contiguous float32 array when "
                "psf_model is given: it is updated in place with the "
                "PSF-invalid sentinel"
            )
    if not fpfs_config.sigma_shapelets1 > 0:
        raise ValueError(
            "sigma_shapelets1 must be set (> 0): it is the measurement "
            "kernel required for shear estimation."
        )
    shapelet_norder(fpfs_config.shape_order)
    direct = direct_err = None
    if kernel_size_columns(fpfs_config.kernel_size_from):
        if fpfs_config.sigma_psf > 0:
            raise ValueError(
                "the flux of a galaxy-sized kernel takes its reference PSF "
                "width from sigma_shapelets1 / sqrt(2); leave sigma_psf unset"
            )
        direct = kernel_sigma(
            *galaxy_size2(detection, fpfs_config.kernel_size_from),
            sigma_base=fpfs_config.sigma_shapelets1,
            galaxy_sigma_max=fpfs_config.galaxy_sigma_max,
        )
        direct_err = kernel_sigma2_err(
            detection, fpfs_config.kernel_size_from,
            sigma_base=fpfs_config.sigma_shapelets1,
            galaxy_sigma_max=fpfs_config.galaxy_sigma_max,
        )
    if fpfs_config.sigma_psf > 0:
        kernel_sizes = [fpfs_config.sigma_shapelets1]
        if fpfs_config.sigma_shapelets2 > 0:
            kernel_sizes.append(fpfs_config.sigma_shapelets2)
        if not fpfs_config.sigma_psf < min(kernel_sizes):
            raise ValueError(
                f"sigma_psf ({fpfs_config.sigma_psf}) must be smaller than "
                f"every kernel size in use ({kernel_sizes}): the flux "
                "window is sqrt(sigma_kernel^2 - sigma_psf^2)"
            )

    flux_kernels = [
        (f"{FLUX_GAUSS_KERNEL}{i + 1}", float(sg))
        for i, sg in enumerate(fpfs_config.flux_gauss_sigmas)
    ]
    if flux_kernels:
        if len(flux_kernels) > 4:
            raise ValueError("at most four flux_gauss_sigmas")
        for _, sg in flux_kernels:
            if not 0 < sg < 3.0:
                raise ValueError(
                    f"flux_gauss_sigmas must lie in (0, 3) arcsec, got {sg}"
                )
            if not fpfs_config.flux_gauss_sigma_psf < sg:
                raise ValueError(
                    "flux_gauss_sigma_psf "
                    f"({fpfs_config.flux_gauss_sigma_psf}) must be smaller "
                    f"than every flux_gauss_sigmas ({sg})"
                )

    def measure(
        sigma_shapelets, kernel, flux=None, delta=None, direct=None,
    ):
        return _measure_kernel_catalog(
            fpfs_config=fpfs_config,
            pixel_scale=pixel_scale,
            gal_array=gal_array,
            noise_array=noise_array,
            noise2_array=noise2_array,
            detection=detection,
            psf_object=psf_object,
            psf_array=psf_array,
            noise_variance=noise_variance,
            fpfs_c0=fpfs_c0,
            sigma_shapelets=sigma_shapelets,
            kernel=kernel,
            base_column_name=base_column_name,
            n_mask_base=n_mask_base,
            n_mask_base_max=n_mask_base_max,
            psf_model=psf_model,
            psf_offset=psf_offset,
            renoise_mode=renoise_mode,
            renoise_c=renoise_c,
            renoise_delta=renoise_delta,
            noise_corr=noise_corr,
            noise_rotated=noise_rotated,
            flux_kernels=flux,
            psf_delta=delta,
            direct=direct,
            direct_err=None if direct is None else direct_err,
        )

    # PSF-model correction (the average PSF residual), on the grid of
    # the per-source PSF stamp
    delta = None
    if psf_correction is not None:
        if psf_model is None:
            raise ValueError(
                "psf_correction is applied to the native per-source PSF "
                "(psf_model); correct the 2-D psf_array stamp instead"
            )
        delta = resize_array(
            np.asarray(psf_correction, dtype=np.float64),
            (fpfs_config.npix, fpfs_config.npix),
        )

    # One GIL-released C++ pass per kernel (fpfs.ForceTask, structured
    # like task.Task) writes finished rows straight into the final
    # column names -- the band prefix included -- so no numpy column
    # surgery or renaming happens here.  The flux_gauss kernels ride
    # along in the fpfs1 pass.
    fpfs1 = measure(
        fpfs_config.sigma_shapelets1, "fpfs1", flux=flux_kernels,
        delta=None if flux_kernels else delta, direct=direct,
    )
    if delta is not None and flux_kernels:
        # the flux_gauss kernels stay those of the uncorrected PSF (the
        # pass above); the fpfs1 kernel (shapes and flux_fpfs1 /
        # s2n_fpfs1) comes from a second pass with the corrected PSF
        corrected = measure(
            fpfs_config.sigma_shapelets1, "fpfs1", delta=delta,
            direct=direct,
        )
        for name in corrected.dtype.names:
            fpfs1[name] = corrected[name]
    out_list = [fpfs1]
    if fpfs_config.sigma_shapelets2 > 0:
        out_list.append(
            measure(fpfs_config.sigma_shapelets2, "fpfs2", delta=delta)
        )
    # A single kernel needs no merge; two kernels keep the original rfn
    # merge (values and column order are unchanged either way).
    if len(out_list) == 1:
        return out_list[0]
    return rfn.merge_arrays(out_list, flatten=True, usemask=False)


def direct_shapelets(
    npix: int, ncol: int, pixel_scale: float, sigma: float, kmax: float
):
    """Shapelet basis evaluated at the kernel size ``sigma`` [arcsec]
    and its derivative along ``t = sigma**2``, as the
    per-source kernel size uses them: ``(npix, npix // 2 + 1,
    2 * ncol)``, the ``ncol`` (9 or 12) modes then their derivatives.
    ``kmax`` is the Fourier cutoff in 1 / pixel."""
    return _direct_shapelets(npix, ncol, pixel_scale, sigma, kmax)


__all__ = [
    "measure_fpfs", "measure_fpfs_shape", "measure_shapelets_dg",
]
