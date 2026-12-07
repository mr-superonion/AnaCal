"""PSF-model correction of the FPFS kernels:
``anacal.fpfs.process_image(psf_correction=...)`` gives every source's
native PSF + the average PSF residual, normalised to unit sum.  Every FPFS
kernel (shapes and flux_fpfs / s2n_fpfs) uses the corrected PSF; only the
Gaussian-aperture fluxes (``flux_gauss*``) stay those of the uncorrected
PSF.  Checked against 1 x 1 GridPsfModel runs:

- a zero correction changes nothing;
- a correction proportional to the PSF, or any other one: FPFS columns
  equal the corrected-stamp run, flux_gauss columns the uncorrected run.
"""

import anacal
import numpy as np
import pytest

from ..fixtures import cosmos_centres, cosmos_scene


def _setup():
    noise_std = 0.37
    fpfs_config = anacal.fpfs.FpfsConfig(
        sigma_shapelets1=0.52, sigma_shapelets2=0.45
    )
    gal_array, psf_array = cosmos_scene()
    psf_array = psf_array / psf_array.sum()   # PSF models are normalised
    gal_array = gal_array + np.random.RandomState(1).normal(
        scale=noise_std, size=gal_array.shape
    )
    noise_array = np.random.RandomState(10**6 + 1).normal(
        scale=noise_std, size=gal_array.shape
    )
    kwargs = dict(
        fpfs_config=fpfs_config,
        mag_zero=30.0,
        gal_array=gal_array,
        psf_array=psf_array,
        pixel_scale=0.2,
        noise_variance=max(noise_std**2, 0.23),
        noise_array=noise_array,
        detection=cosmos_centres(),
    )
    return kwargs, psf_array, gal_array.shape


def _grid(stamp, shape):
    return anacal.psf.GridPsfModel(
        stamps=np.ascontiguousarray(stamp[None, None], dtype=np.float64),
        dx=float(shape[1]),
        dy=float(shape[0]),
    )


def _pad(image, n):
    """An odd-sized image centred on pixel (n // 2, n // 2) of n x n."""
    out = np.zeros((n, n))
    h = image.shape[0] // 2
    c = n // 2
    out[c - h:c + h + 1, c - h:c + h + 1] = image
    return out


def _corrected(psf, delta):
    out = psf + _pad(delta, psf.shape[0])
    return out / out.sum()


def _delta_image():
    yy, xx = np.mgrid[-12:13, -12:13]
    r2 = xx * xx + yy * yy
    return 2e-3 * np.exp(-r2 / 8.0) - 1e-3 * np.exp(-r2 / 30.0)


def _is_shape(name):
    """columns measured with the corrected PSF: every FPFS kernel (shapes
    and flux_fpfs / s2n_fpfs); only flux_gauss* is uncorrected"""
    return "gauss" not in name


def _assert_same(out, ref, names=None):
    for name in names or ref.dtype.names:   # NaN-aware: q is NaN at shape_order=2
        np.testing.assert_allclose(out[name], ref[name], rtol=1e-10, atol=1e-12, err_msg=name)


def _assert_split(out, shape_ref, flux_ref):
    """shape columns as shape_ref, every other column as flux_ref"""
    names = out.dtype.names
    assert any(_is_shape(n) for n in names) and any(not _is_shape(n) for n in names)
    _assert_same(out, shape_ref, [n for n in names if _is_shape(n)])
    _assert_same(out, flux_ref, [n for n in names if not _is_shape(n)])


def test_zero_correction_is_no_correction():
    kwargs, psf, shape = _setup()
    ref = anacal.fpfs.process_image(psf_model=_grid(psf, shape), **kwargs)
    out = anacal.fpfs.process_image(
        psf_model=_grid(psf, shape),
        psf_correction=np.zeros((25, 25)),
        **kwargs,
    )
    _assert_same(out, ref)


def test_correction_proportional_to_psf_changes_nothing():
    kwargs, psf, shape = _setup()
    c = psf.shape[0] // 2
    # the PSF is (nearly) inside the 25 x 25 centre, so PSF + delta is
    # ~1.05 PSF and normalising it gives back ~the PSF
    delta = 0.05 * psf[c - 12:c + 13, c - 12:c + 13]
    plain = anacal.fpfs.process_image(psf_model=_grid(psf, shape), **kwargs)
    ref = anacal.fpfs.process_image(psf_model=_grid(_corrected(psf, delta), shape), **kwargs)
    out = anacal.fpfs.process_image(
        psf_model=_grid(psf, shape), psf_correction=delta, **kwargs,
    )
    _assert_split(out, ref, plain)


def test_correction_equals_corrected_stamp():
    kwargs, psf, shape = _setup()
    mean = _delta_image()
    ref = anacal.fpfs.process_image(psf_model=_grid(_corrected(psf, mean), shape), **kwargs)
    plain = anacal.fpfs.process_image(psf_model=_grid(psf, shape), **kwargs)
    out = anacal.fpfs.process_image(
        psf_model=_grid(psf, shape), psf_correction=mean, **kwargs,
    )
    _assert_split(out, ref, plain)
    # the correction does change the shapes
    assert not np.allclose(out["fpfs1_e1"], plain["fpfs1_e1"])


def test_correction_needs_native_psf():
    kwargs, _, _ = _setup()
    with pytest.raises(ValueError, match="native per-source PSF"):
        anacal.fpfs.process_image(
            psf_correction=np.zeros((25, 25)), **kwargs
        )
