"""FPFS measurements against the simulation INPUT.

Elliptical Gaussian galaxies of known flux, size and ellipticity behind
Moffat PSFs, a different PSF in each band.  The smoothed, PSF-free image
is a Gaussian of covariance S = C + sigma^2 I, so every moment, the
ellipticity, its shear response and the flux have an exact value, worked
out here from the input alone.
"""

import dataclasses

import numpy as np
import pytest

from .test_fpfs_kernel_size import FLUXES, F, _scene

SIGMA = 0.6
U = 0.12


def _covariance(e, g=(0.0, 0.0)):
    """Intrinsic covariance [arcsec^2] of the input galaxy sheared by g."""
    c0 = U * np.array([[1 + e[0], e[1]], [e[1], 1 - e[0]]])
    a = np.array([[1 + g[0], g[1]], [g[1], 1 - g[0]]])
    return a @ c0 @ a.T


def _expected(flux, cov, c0):
    """The fixed kernel's observables of a Gaussian galaxy."""
    s = np.linalg.inv(cov + SIGMA**2 * np.eye(2))
    m00 = flux * np.sqrt(np.linalg.det(s)) / (2.0 * np.pi)
    m22c = m00 * SIGMA**2 * (s[1, 1] - s[0, 0]) / np.sqrt(2.0)
    m22s = -m00 * SIGMA**2 * 2.0 * s[0, 1] / np.sqrt(2.0)
    return dict(
        m00=m00,
        m20=m00 * (1.0 - SIGMA**2 * np.trace(s)),
        m22c=m22c,
        m22s=m22s,
        e1=m22c / (m00 + c0),
        e2=m22s / (m00 + c0),
    )


@pytest.mark.parametrize("e", [(0.0, 0.0), (0.25, -0.15), (-0.1, 0.4)])
def test_moments_shape_and_response_of_a_known_galaxy(e):
    """Moments and ellipticity are those of the input galaxy, and the
    measured shear responses are the derivatives of those values when
    the INPUT galaxy is sheared."""
    cfg = F.FpfsConfig(sigma_shapelets1=SIGMA)
    bands, det = _scene(cfg, u=U, e=e, moffat=True)
    dg = 1e-4
    for ib, bd in enumerate(bands):
        bd = dict(bd)
        c = dataclasses.replace(bd.pop("fpfs_config"), sigma_shapelets1=SIGMA)
        cat = F.process_image(fpfs_config=c, detection=det, **bd)
        assert bd["mag_zero"] == 31.4    # where c0 is defined
        c0 = c.c0
        p = bd["base_column_name"] + "fpfs1_"
        true = _expected(FLUXES[ib], _covariance(e), c0)
        for name, value in true.items():
            unit = 1.0 if name in ("e1", "e2") else true["m00"]
            np.testing.assert_allclose(
                cat[p + name], value, rtol=0, atol=1e-6 * unit, err_msg=name
            )
        for tag, d in (("dg1", (dg, 0.0)), ("dg2", (0.0, dg))):
            up = _expected(FLUXES[ib], _covariance(e, d), c0)
            dn = _expected(
                FLUXES[ib], _covariance(e, (-d[0], -d[1])), c0
            )
            for name in true:
                unit = 1.0 if name in ("e1", "e2") else true["m00"]
                np.testing.assert_allclose(
                    cat[f"{p}d{name}_{tag}"],
                    (up[name] - dn[name]) / (2.0 * dg),
                    rtol=0, atol=1e-5 * unit, err_msg=f"{name} {tag}",
                )
