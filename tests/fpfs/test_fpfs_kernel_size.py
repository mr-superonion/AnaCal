"""The fpfs1 kernel sized per galaxy from the detection stage.

``FpfsConfig.kernel_size_from`` picks the kernel: the PSF's alone
("psf"), or sigma^2 = 2 sigma_PSF^2 + sigma_g^2 with the galaxy size
sigma_g^2 from the detection stage's FPFS moments ("fpfs", its column
``fpfs_size2``) or from its Gaussian model fit ("model").

The scenes are galaxies and stars of known size and flux, behind a
different PSF in each band, detected by ``anacal.task.Task`` and then
measured once per band.  Checked against the input: the size and its
shear response, the kernel, the flux, the noise of the size.
"""

import dataclasses

import anacal
import numpy as np
import pytest

F = anacal.fpfs
SCALE = 0.2
NPIX = 64
U_TRUE = 0.09
FLUXES = (1000.0, 2500.0, 400.0)
PSFS = (0.30, 0.36, 0.42)
FLOOR = 0.55
NOISE = (0.3, 0.5, 0.4)
SIGMA_DET = 0.42         # re-smoothing width of the detection stage
GALAXY_SIZES = ("fpfs", "model")
# noise variance stated for the noiseless scenes: none for the moments
# (no safeguard), a real one for the model, whose fit is damped by its
# misfit in units of the noise and would stand still at infinite S/N
VARIANCE = {"psf": None, "fpfs": None, "model": [x**2 for x in NOISE]}


def _gauss_image(n, centres, cov, flux):
    """Point-sampled elliptical Gaussians (covariance in arcsec^2)."""
    y, x = np.mgrid[0:n, 0:n].astype(float)
    img = np.zeros((n, n))
    ci = np.linalg.inv(cov)
    norm = flux * SCALE**2 / (2 * np.pi * np.sqrt(np.linalg.det(cov)))
    for cy, cx in centres:
        sl = (
            slice(max(int(cy) - 40, 0), int(cy) + 41),
            slice(max(int(cx) - 40, 0), int(cx) + 41),
        )
        dx = (x[sl] - cx) * SCALE
        dy = (y[sl] - cy) * SCALE
        q = ci[0, 0] * dx**2 + 2 * ci[0, 1] * dx * dy + ci[1, 1] * dy**2
        img[sl] += norm * np.exp(-0.5 * q)
    return img


def _psf(sig):
    y, x = np.mgrid[0:NPIX, 0:NPIX].astype(float)
    r2 = ((x - NPIX // 2) ** 2 + (y - NPIX // 2) ** 2) * SCALE**2
    p = np.exp(-0.5 * r2 / sig**2)
    return p / p.sum()


def _moffat(sig, beta=3.5):
    """Moffat PSF stamp with the FWHM of a Gaussian of width sig."""
    fwhm = 2.0 * np.sqrt(2.0 * np.log(2.0)) * sig
    rd = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    y, x = np.mgrid[0:NPIX, 0:NPIX].astype(float)
    r2 = ((x - NPIX // 2) ** 2 + (y - NPIX // 2) ** 2) * SCALE**2
    p = (1.0 + r2 / rd**2) ** (-beta)
    return p / p.sum()


def _convolved_image(n, centres, cov, flux, psf):
    """Elliptical Gaussians (covariance in arcsec^2) convolved with a
    PSF stamp: the Gaussian is analytic in Fourier space, the PSF is the
    stamp itself, so deconvolving the stamp gives back the Gaussian."""
    k = 2.0 * np.pi * np.fft.fftfreq(n) / SCALE
    ky, kx = np.meshgrid(k, k, indexing="ij")
    gk = flux * np.exp(-0.5 * (
        cov[0, 0] * kx**2 + 2.0 * cov[0, 1] * kx * ky + cov[1, 1] * ky**2
    ))
    phase = np.zeros((n, n), dtype=complex)
    for cy, cx in centres:
        phase += np.exp(-1j * SCALE * (kx * cx + ky * cy))
    pad = np.zeros((n, n))
    pad[:NPIX, :NPIX] = psf
    pad = np.roll(pad, (-(NPIX // 2), -(NPIX // 2)), axis=(0, 1))
    return np.fft.ifft2(gk * phase * np.fft.fft2(pad)).real


def _scene(
    cfg, g=(0.0, 0.0), e=(0.0, 0.0), ngrid=2, noise=None, seed=0,
    spectral=False, variance=None, fluxes=FLUXES, psfs=PSFS,
    u=U_TRUE, moffat=False,
):
    """Gaussians of intrinsic variance U_TRUE (1 + e), sheared by g, on
    a grid, in three bands with their own flux and PSF, all measured with the
    kernel ``sigma_shapelets1`` of ``cfg``."""
    n = ngrid * 64 + 64
    centres = [
        (64 + 64 * j, 64 + 64 * i) for j in range(ngrid) for i in range(ngrid)
    ]
    c0 = u * np.array([[1 + e[0], e[1]], [e[1], 1 - e[0]]])
    a = np.array([[1 + g[0], g[1]], [g[1], 1 - g[0]]])
    cov = a @ c0 @ a.T
    rng = np.random.RandomState(seed)
    bands = []
    for ib, (fl, ps) in enumerate(zip(fluxes, psfs)):
        if moffat:
            stamp = _moffat(ps)
            img = _convolved_image(n, centres, cov, fl, stamp)
        else:
            stamp = _psf(ps)
            img = _gauss_image(n, centres, cov + ps**2 * np.eye(2), fl)
        bd = dict(
            pixel_scale=SCALE,
            mag_zero=31.4,
            psf_array=stamp,
            base_column_name=f"b{ib}_",
            fpfs_config=cfg,
            noise_variance=1e-30 if variance is None else variance[ib],
        )
        if noise is not None:
            bd["noise_variance"] = noise[ib] ** 2
            img = img + rng.normal(scale=noise[ib], size=img.shape)
            bd["noise_array"] = rng.normal(
                scale=noise[ib], size=img.shape
            ).astype(np.float32)
            if spectral:
                bd["noise2_array"] = rng.normal(
                    scale=noise[ib], size=img.shape
                ).astype(np.float32)
                bd["renoise_mode"] = "spectral"
            img = img.astype(np.float32)
        bd["gal_array"] = img
        bands.append(bd)
    det = np.zeros(len(centres), dtype=[("y", "f8"), ("x", "f8")])
    det["y"] = [c[0] for c in centres]
    det["x"] = [c[1] for c in centres]
    return bands, det


def _cfg(**kw):
    return F.FpfsConfig(sigma_shapelets1=FLOOR, flux_gauss_sigmas=(), **kw)


def _detect(bands, det, use=None, num_epochs=0, task_kw=None):
    """The detection stage at the given centres, on the stack of the
    bands ``use`` (None: all).  Returns the (y, x) record the forced
    measurement takes, with every size column, and the raw catalog."""
    sel = [bands[i] for i in (range(len(bands)) if use is None else use)]
    n = sel[0]["gal_array"].shape[0]

    def stack(key, dtype):
        if sel[0].get(key) is None:
            return None
        return np.stack([np.asarray(b[key], dtype=dtype) for b in sel])

    x1, x2 = det["x"] * SCALE, det["y"] * SCALE
    start = anacal.table.make_catalog_empty(x1, x2)
    start["x1"], start["x2"] = x1, x2
    start["x1_det"], start["x2_det"] = x1, x2
    noise2 = stack("noise2_array", np.float32)
    variance = [b["noise_variance"] for b in sel]
    renoise = None
    if noise2 is not None:
        renoise = anacal.renoise.Setup(
            c=0.1, delta=0.01, noise_rotated=True, mode="spectral",
            spectra=[
                anacal.renoise.make_noise_spectrum(n, SCALE, v, None)
                for v in variance
            ],
        )
    task = anacal.task.Task(
        scale=SCALE, sigma_arcsec=SIGMA_DET, snr_peak_min=5.0,
        omega_f=0.218, omega_v=0.011, stamp_size=NPIX,
        num_epochs=num_epochs, force_center=True, force_size=False,
        **(task_kw or {}),
    )
    cat = task.process_image(
        stack("gal_array", np.float32),
        stack("psf_array", np.float64),
        variance=variance,
        cell_list=anacal.geometry.get_cell_list(
            img_nx=n, img_ny=n, cell_nx=n, cell_ny=n, cell_overlap=0,
            scale=SCALE,
        ),
        detection=start,
        noise_array=stack("noise_array", np.float32),
        noise2_array=noise2,
        renoise=renoise,
    )
    np.testing.assert_array_equal(cat["x1_det"], x1)
    return _record(det, cat), cat


def _record(det, cat):
    names = [c for v in F.KERNEL_SIZE_COLUMNS.values() for c in v]
    out = np.zeros(
        len(det), dtype=[("y", "f8"), ("x", "f8")] + [(c, "f8") for c in names]
    )
    out["y"], out["x"] = det["y"], det["x"]
    for c in names:
        out[c] = cat[c]
    return out


def _given_size(det, size2, dsize2_dg1=0.0, err=0.0):
    """A detection record with a stated galaxy size."""
    out = np.zeros(
        len(det), dtype=[("y", "f8"), ("x", "f8")]
        + [(c, "f8") for c in F.KERNEL_SIZE_COLUMNS["fpfs"]],
    )
    out["y"], out["x"] = det["y"], det["x"]
    out["fpfs_size2"], out["fpfs_dsize2_dg1"] = size2, dsize2_dg1
    out["fpfs_size2_err"] = err
    return out


def _force(bd, det, **kw):
    bd = dict(bd)
    cfg = dataclasses.replace(bd.pop("fpfs_config"), **kw)
    return F.process_image(fpfs_config=cfg, detection=det, **bd)


def _bound(u, s_base=FLOOR, s_gal_max=1.2):
    """sigma^2 of the kernel: s_base^2 + u, with u as given up to
    (s_gal_max / 1.2)^2 and smoothly capped at s_gal_max^2 above, and the
    sum smoothly floored at s_base^2."""
    hi, lo = s_gal_max**2, (s_gal_max / 1.2) ** 2
    u = np.where(u > lo, lo + (hi - lo) * np.tanh((u - lo) / (hi - lo)), u)
    eps = 0.02 * s_base**2
    return s_base**2 + 0.5 * (u + np.sqrt(u * u + eps * eps))


def _true_size2(e, g=(0.0, 0.0)):
    """The size the moments of the INPUT galaxy give: exact for a round
    one; for an elliptical one u = t (m00 + m20) / (m00 - m20) with the
    analytic moments of the Gaussian, t = 2 SIGMA_DET^2."""
    c0 = U_TRUE * np.array([[1 + e[0], e[1]], [e[1], 1 - e[0]]])
    a = np.array([[1 + g[0], g[1]], [g[1], 1 - g[0]]])
    t = 2.0 * SIGMA_DET**2
    tr = t * np.trace(np.linalg.inv(a @ c0 @ a.T + t * np.eye(2)))
    return t * (2.0 - tr) / tr


# ------------------------------------------------- the detection column
@pytest.mark.parametrize("use", [[1], None])
@pytest.mark.parametrize("sigma_gal", [0.0, 0.3, 0.412, 0.6])
def test_detected_size_is_the_input_size(use, sigma_gal):
    """sigma_g^2 of round Gaussians behind Moffat PSFs, from one band and
    from the stack of three bands with different PSFs and fluxes."""
    bands, det = _scene(_cfg(), u=sigma_gal**2, moffat=True)
    rec, _ = _detect(bands, det, use=use)
    np.testing.assert_allclose(
        rec["fpfs_size2"], sigma_gal**2, rtol=0, atol=2e-6
    )


def test_detected_size_response():
    """dsize2/dg is the derivative of the input galaxy's size under
    shear, round or elliptical."""
    dg = 1e-4
    for e in ((0.0, 0.0), (0.25, -0.15)):
        bands, det = _scene(_cfg(), e=e, moffat=True)
        rec, _ = _detect(bands, det, use=[1])
        np.testing.assert_allclose(
            rec["fpfs_size2"], _true_size2(e), rtol=2e-5
        )
        for tag, d in (("dg1", (dg, 0.0)), ("dg2", (0.0, dg))):
            fd = (
                _true_size2(e, d) - _true_size2(e, (-d[0], -d[1]))
            ) / (2.0 * dg)
            np.testing.assert_allclose(
                rec[f"fpfs_dsize2_{tag}"], fd, rtol=0, atol=3e-5 * U_TRUE
            )


@pytest.mark.parametrize("spectral", [False, True])
@pytest.mark.parametrize("use", [[1], None])
def test_noise_safeguard(use, spectral):
    """size2 = N D / (D^2 + V_D) with N = 2 sigma^2 m2, D = 2 m0 - m2:
    V_D solved from the catalog is one number, and it is the scatter of
    D over many sources of the same input."""
    dd, vd = [], []
    for seed in range(8):
        bands, det = _scene(
            _cfg(), ngrid=6, noise=NOISE, seed=70 + seed, spectral=spectral
        )
        _, cat = _detect(bands, det, use=use)
        d = 2.0 * cat["fpfs_m0"] - cat["fpfs_m2"]
        num = 2.0 * SIGMA_DET**2 * cat["fpfs_m2"]
        dd.append(d)
        vd.append(num * d / cat["fpfs_size2"] - d * d)
    dd, vd = np.concatenate(dd), np.concatenate(vd)
    np.testing.assert_allclose(vd, np.median(vd), rtol=1e-6)
    # a standard deviation from n values is good to 1 / sqrt(2 n)
    n = len(dd)
    assert abs(dd.std() / np.sqrt(vd[0]) - 1.0) < 4.0 / np.sqrt(2.0 * n)


# ------------------------------------------------- the per-source kernel
@pytest.mark.parametrize("ncol,norder", [(9, 4), (12, 6)])
def test_direct_basis(ncol, norder):
    """The basis evaluated at one width is the tabulated basis of that
    width, and its derivative along t = sigma^2 is the finite
    difference of the tabulated basis."""
    sig, kmax = 0.6, 3.1
    ref, _ = F.shapelets2d(
        norder=norder, npix=NPIX, sigma=SCALE / sig, kmax=kmax
    )
    d = F.direct_shapelets(NPIX, ncol, SCALE, sig, kmax)
    assert d.shape == (NPIX, NPIX // 2 + 1, 2 * ncol)
    assert np.all(d.imag == 0.0)
    val = np.transpose(d[:, :, :ncol].real, (2, 0, 1))
    np.testing.assert_allclose(
        val, ref, rtol=0, atol=1e-14 * np.abs(ref).max()
    )
    eps = 1e-5
    up, _ = F.shapelets2d(
        norder=norder, npix=NPIX, sigma=SCALE / np.sqrt(sig**2 + eps),
        kmax=kmax,
    )
    dn, _ = F.shapelets2d(
        norder=norder, npix=NPIX, sigma=SCALE / np.sqrt(sig**2 - eps),
        kmax=kmax,
    )
    fd = (up - dn) / (2.0 * eps)
    der = np.transpose(d[:, :, ncol:].real, (2, 0, 1))
    for i in range(ncol):
        np.testing.assert_allclose(
            der[i], fd[i], rtol=0, atol=1e-8 * np.abs(fd[i]).max()
        )
    # d m00 / dt = (m20 - m00) / (2 t)
    np.testing.assert_allclose(
        der[0], (val[1] - val[0]) / (2.0 * sig**2),
        rtol=0, atol=1e-14 * np.abs(der[0]).max(),
    )


@pytest.mark.parametrize("spectral", [False, True])
def test_frozen_width_is_the_fixed_kernel(spectral, monkeypatch):
    """With every source at sigma_shapelets1 and no size response the
    per-source kernel is the fixed one, in every column: moments,
    responses, flux, uncertainty, S/N, and the flux_gauss family of the
    same pass."""
    monkeypatch.setattr(
        F, "kernel_sigma",
        lambda u, d1, d2, sigma_base, galaxy_sigma_max: (
            np.full(len(u), sigma_base), 0.0 * d1, 0.0 * d2
        ),
    )
    cfg = F.FpfsConfig(sigma_shapelets1=FLOOR)
    bands, det = _scene(
        cfg, e=(0.15, -0.1), noise=NOISE, seed=3, spectral=spectral
    )
    for bd in bands:
        fixed = _force(bd, det)
        free = _force(bd, _given_size(det, U_TRUE), kernel_size_from="fpfs")
        p = bd["base_column_name"]
        extra = [n for n in free.dtype.names if n not in fixed.dtype.names]
        assert extra == [
            p + "fpfs1_sigma", p + "fpfs1_dsigma_dg1", p + "fpfs1_dsigma_dg2"
        ]
        assert any("gauss2" in n for n in fixed.dtype.names)
        for name in fixed.dtype.names:
            np.testing.assert_allclose(
                free[name], fixed[name],
                rtol=1e-10, atol=1e-10 * np.abs(fixed[name]).max(),
                err_msg=name,
            )


def test_size_derivative():
    """The size term of every response is the derivative of the measured
    quantity along the galaxy size."""
    bands, det = _scene(_cfg(), e=(0.15, -0.1), noise=NOISE, seed=5)
    bd, n = bands[1], len(det)
    u0 = 0.05 + 0.4 * np.random.RandomState(2).rand(n)
    delta = 1e-4

    def run(u, du):
        rec = _given_size(det, u, du, err=0.02)
        return _force(bd, rec, kernel_size_from="fpfs")

    base, unit = run(u0, 0.0), run(u0, 1.0)
    plus, minus = run(u0 + delta, 0.0), run(u0 - delta, 0.0)
    for value, resp in (
        ("fpfs1_sigma", "fpfs1_dsigma_dg1"),
        ("fpfs1_m00", "fpfs1_dm00_dg1"), ("fpfs1_m20", "fpfs1_dm20_dg1"),
        ("fpfs1_m22c", "fpfs1_dm22c_dg1"), ("fpfs1_m22s", "fpfs1_dm22s_dg1"),
        ("fpfs1_e1", "fpfs1_de1_dg1"), ("fpfs1_e2", "fpfs1_de2_dg1"),
        ("flux_fpfs1", "dflux_fpfs1_dg1"), ("s2n_fpfs1", "ds2n_fpfs1_dg1"),
        ("flux_fpfs1_err", "dflux_fpfs1_err_dg1"),
    ):
        got = unit["b1_" + resp] - base["b1_" + resp]
        fd = (plus["b1_" + value] - minus["b1_" + value]) / (2.0 * delta)
        np.testing.assert_allclose(
            got, fd, rtol=1e-6, atol=1e-7 * np.abs(fd).max(), err_msg=value
        )


# ------------------------------------------------- detection to flux
@pytest.mark.parametrize("size_from", GALAXY_SIZES)
@pytest.mark.parametrize("use", [[1], None])
@pytest.mark.parametrize("sigma_gal", [0.3, 0.412, 0.5])
def test_flux_is_the_input_flux(size_from, use, sigma_gal):
    """Isolated Gaussians behind Moffat PSFs, detected in one band or in
    all, then measured once per band: the kernel is 2 sigma_PSF^2 +
    sigma_g^2 of the INPUT galaxy, the same in every band, and the flux
    is the input flux (off only by the smooth floor of the width)."""
    bands, det = _scene(
        _cfg(), u=sigma_gal**2, moffat=True, variance=VARIANCE[size_from]
    )
    rec, _ = _detect(bands, det, use=use, num_epochs=30)
    for ib, bd in enumerate(bands):
        cat = _force(bd, rec, kernel_size_from=size_from)
        np.testing.assert_allclose(
            cat[f"b{ib}_fpfs1_sigma"] ** 2, _bound(sigma_gal**2), rtol=1e-4
        )
        np.testing.assert_allclose(
            cat[f"b{ib}_flux_fpfs1"], FLUXES[ib], rtol=5e-4
        )
        np.testing.assert_allclose(cat[f"b{ib}_fpfs1_e1"], 0.0, atol=1e-6)


@pytest.mark.parametrize("size_from", ("psf",) + GALAXY_SIZES)
def test_star_flux_is_the_input_flux(size_from):
    """Stars of known flux: exact for the PSF-sized kernel and for
    flux_gauss1.  With a measured size the smooth floor lifts sigma^2 by
    1%, so the flux is 2 - 1 / 1.01 = 1.0099 times the input."""
    cfg = F.FpfsConfig(sigma_shapelets1=FLOOR)
    bands, det = _scene(
        cfg, u=0.0, moffat=True, variance=VARIANCE[size_from]
    )
    rec, _ = _detect(bands, det, num_epochs=30)
    ratio = 1.0 if size_from == "psf" else 2.0 - 1.0 / 1.01
    for ib, bd in enumerate(bands):
        cat = _force(bd, rec, kernel_size_from=size_from)
        np.testing.assert_allclose(
            cat[f"b{ib}_flux_gauss1"], FLUXES[ib], rtol=1e-6
        )
        np.testing.assert_allclose(
            cat[f"b{ib}_flux_fpfs1"], FLUXES[ib] * ratio, rtol=1e-5
        )


def test_flux_gauss2_of_its_matched_galaxy():
    """flux_gauss2 is the total flux of a round Gaussian galaxy of
    variance 0.70^2 - 2 x 0.4^2 (0.412 arcsec), whatever the kernel
    option; flux_gauss1, the total flux of a star, misses part of it."""
    cfg = F.FpfsConfig(sigma_shapelets1=FLOOR)
    s1, s2 = cfg.flux_gauss_sigmas
    ref2 = cfg.flux_gauss_sigma_psf**2
    u = s2**2 - 2.0 * ref2
    np.testing.assert_allclose(np.sqrt(u), 0.412, atol=5e-4)
    bands, det = _scene(cfg, u=u, moffat=True)
    rec, _ = _detect(bands, det, use=[1])
    for size_from in ("psf", "fpfs"):
        for ib, bd in enumerate(bands):
            cat = _force(bd, rec, kernel_size_from=size_from)
            np.testing.assert_allclose(
                cat[f"b{ib}_flux_gauss2"], FLUXES[ib], rtol=1e-6
            )
            np.testing.assert_allclose(
                cat[f"b{ib}_flux_gauss1"],
                FLUXES[ib] * 2.0 * (s1**2 - ref2) / (u + s1**2), rtol=1e-6,
            )


def test_shear_response_from_detection_to_flux():
    """Paired shears of the input through detection and measurement: the
    responses of the width, moments, shapes, flux, its uncertainty
    and S/N are the finite
    differences of the measured values."""
    variance = [x**2 for x in NOISE]
    dg = 0.005

    def run(g):
        bands, det = _scene(_cfg(), g=g, e=(0.15, -0.1), variance=variance)
        rec, _ = _detect(bands, det, use=[1])
        return [_force(bd, rec, kernel_size_from="fpfs") for bd in bands]

    o0 = run((0.0, 0.0))
    for i, tag in enumerate(("dg1", "dg2")):
        gp = [0.0, 0.0]
        gp[i] = dg
        op, om = run(tuple(gp)), run(tuple(-x for x in gp))
        for ib, c in enumerate(o0):
            p = f"b{ib}_"
            for value, resp in (
                ("fpfs1_sigma", f"fpfs1_dsigma_{tag}"),
                ("fpfs1_m00", f"fpfs1_dm00_{tag}"),
                ("fpfs1_m20", f"fpfs1_dm20_{tag}"),
                ("fpfs1_m22c", f"fpfs1_dm22c_{tag}"),
                ("fpfs1_m22s", f"fpfs1_dm22s_{tag}"),
                ("fpfs1_e1", f"fpfs1_de1_{tag}"),
                ("fpfs1_e2", f"fpfs1_de2_{tag}"),
                ("flux_fpfs1", f"dflux_fpfs1_{tag}"),
                ("flux_fpfs1_err", f"dflux_fpfs1_err_{tag}"),
                ("s2n_fpfs1", f"ds2n_fpfs1_{tag}"),
            ):
                fd = (op[ib][p + value] - om[ib][p + value]) / (2 * dg)
                ref = np.abs(c[p + f"fpfs1_de1_{tag}"]).max() if (
                    "_e" in value
                ) else np.abs(fd).max()
                np.testing.assert_allclose(
                    c[p + resp], fd, rtol=2e-4, atol=2e-4 * ref,
                    err_msg=f"{value} {tag}",
                )


@pytest.mark.parametrize("spectral", [False, True])
@pytest.mark.parametrize("sigma_gal", [0.2, 0.3, 0.5])
def test_noisy_flux_and_its_uncertainty(sigma_gal, spectral):
    """With noise, against the input: the detected size scatters about
    the input size by fpfs_size2_err; the mean flux is the input flux; and
    the flux scatters about it by flux_fpfs1_err, at the INPUT size
    (stated without error) and at the size measured by the detection
    stage, in the detection band and in a band it did not use."""
    u = sigma_gal**2
    pull = {}
    for seed in range(12):
        bands, det = _scene(
            _cfg(), ngrid=6, noise=NOISE, seed=200 + seed, moffat=True,
            spectral=spectral, u=u, fluxes=(1500.0, 2500.0, 2000.0),
            psfs=(0.36, 0.36, 0.36),
        )
        rec, _ = _detect(bands, det, use=[1])
        pull.setdefault("size", []).append(
            (rec["fpfs_size2"] - u) / rec["fpfs_size2_err"]
        )
        for name, d in (("given", _given_size(det, u)), ("measured", rec)):
            for ib, fl in ((1, 2500.0), (2, 2000.0)):
                # the smooth floor of the width, 1% of s_base^2 at most
                true = fl * 2.0 * (
                    _bound(u) - FLOOR**2 / 2
                ) / (_bound(u) + u)
                cat = _force(bands[ib], d, kernel_size_from="fpfs")
                pull.setdefault((name, ib), []).append(
                    (cat[f"b{ib}_flux_fpfs1"] - true)
                    / cat[f"b{ib}_flux_fpfs1_err"]
                )
    for name, v in pull.items():
        v = np.concatenate(v)
        n = len(v)
        assert abs(v.mean()) < 4.0 * v.std() / np.sqrt(n), name
        # a standard deviation from n values is good to 1 / sqrt(2 n)
        assert abs(v.std() - 1.0) < 4.0 / np.sqrt(2.0 * n), name


def test_uncertainty_of_the_other_kernels():
    """The model fit states no uncertainty of its size: flux_fpfs1_err is
    that at the given size, with zero response.  It has none for the
    PSF-sized kernel either, which does not depend on the galaxy."""
    variance = [x**2 for x in NOISE]
    bands, det = _scene(_cfg(), e=(0.15, -0.1), variance=variance)
    rec, _ = _detect(bands, det, use=[1], num_epochs=30)
    u, d1, _ = F.galaxy_size2(rec, "model")
    assert np.all(d1 != 0.0)
    same = _given_size(det, u)
    for size_from in ("psf", "model"):
        cat = _force(bands[1], rec, kernel_size_from=size_from)
        for tag in ("dg1", "dg2"):
            assert np.all(cat[f"b1_dflux_fpfs1_err_{tag}"] == 0.0)
    ref = _force(bands[1], same, kernel_size_from="fpfs")
    np.testing.assert_allclose(
        cat["b1_flux_fpfs1_err"], ref["b1_flux_fpfs1_err"], rtol=1e-12
    )


# ------------------------------------------------- options and rows
def test_options():
    cfg = _cfg()
    assert cfg.kernel_size_from == "psf"
    bands, det = _scene(cfg)
    bd = bands[0]
    plain = _force(bd, det)
    assert not any("fpfs1_sigma" in n for n in plain.dtype.names)
    for size_from in GALAXY_SIZES:
        with pytest.raises(ValueError, match="lacks the size columns"):
            _force(bd, det, kernel_size_from=size_from)
    with pytest.raises(ValueError, match="must be one of"):
        _force(bd, det, kernel_size_from="afpfs")
    rec = _given_size(det, U_TRUE)
    with pytest.raises(ValueError, match="leave sigma_psf unset"):
        _force(bd, rec, kernel_size_from="fpfs", sigma_psf=0.3)
    for bad in (-1.0, 0.0, 3.0):
        with pytest.raises(ValueError, match="galaxy_sigma_max"):
            _force(bd, rec, kernel_size_from="fpfs", galaxy_sigma_max=bad)


def test_kernel_bounds():
    """The width stays between the point-source kernel and that of the
    capped galaxy size, and its response is the derivative of the bounded
    width."""
    u = np.linspace(-0.3, 4.0, 60)
    one, zero = np.ones_like(u), np.zeros_like(u)
    sig, d1, d2 = F.kernel_sigma(u, one, zero, FLOOR, 0.9)
    assert np.all(sig > FLOOR)
    assert np.all(sig**2 < FLOOR**2 + 0.9**2 + 1e-3)
    assert np.all(np.diff(sig) > 0) and np.all(d2 == 0.0)
    h = 1e-6
    up, dn = (F.kernel_sigma(u + s, one, zero, FLOOR, 0.9)[0] for s in (h, -h))
    np.testing.assert_allclose(
        d1, (up - dn) / (2 * h), rtol=1e-5, atol=1e-7
    )
    np.testing.assert_allclose(sig**2, _bound(u, s_gal_max=0.9), rtol=1e-13)


def test_cap_leaves_sizes_below_one_arcsec_alone():
    """Below sigma_g = 1 arcsec the result does not depend on the cap at
    all; above, value, slope and curvature join on smoothly."""
    u = np.linspace(-0.3, 1.0, 40)
    y, slope, curv = F._smooth_cap(u, 1.0, 1.44)
    np.testing.assert_array_equal(y, u)
    np.testing.assert_array_equal(slope, 1.0)
    np.testing.assert_array_equal(curv, 0.0)
    h = 1e-5
    y, slope, curv = F._smooth_cap(np.array([1.0 + h]), 1.0, 1.44)
    np.testing.assert_allclose(y, 1.0 + h, rtol=1e-13)
    np.testing.assert_allclose(slope, 1.0, rtol=1e-8)
    np.testing.assert_allclose(curv, 0.0, atol=2e-4)
    v = np.linspace(1.01, 3.0, 30)
    (yu, su, _), (yd, sd, _) = (
        F._smooth_cap(v + s, 1.0, 1.44) for s in (h, -h)
    )
    y, slope, curv = F._smooth_cap(v, 1.0, 1.44)
    np.testing.assert_allclose(slope, (yu - yd) / (2 * h), atol=1e-8)
    np.testing.assert_allclose(curv, (su - sd) / (2 * h), atol=1e-8)


def test_size_cap_is_the_same_for_every_psf():
    """A galaxy above the default cap of 1.2 arcsec gets that size, with
    no shear response, whatever the PSF of the band."""
    u = np.array([4.0, 25.0, 1e4])
    one = np.ones_like(u)
    for s_base in (0.3, FLOOR, 0.8):
        sig, d1, _ = F.kernel_sigma(u, one, one, s_base)
        np.testing.assert_allclose(sig**2 - s_base**2, 1.2**2, rtol=2e-4)
        np.testing.assert_allclose(d1, 0.0, atol=1e-5)


def test_skipped_rows():
    """Masked sources and sources without a size are zero rows."""
    bands, det = _scene(_cfg(), noise=NOISE, seed=9)
    rec = _given_size(det, U_TRUE)
    rec["fpfs_size2"][2] = np.nan
    mask = np.zeros(len(det), dtype=np.float32)
    mask[1] = 0.5
    cat = _force(
        dict(bands[0], n_mask_base=mask, n_mask_base_max=0.1), rec,
        kernel_size_from="fpfs",
    )
    for name in cat.dtype.names:
        assert np.all(cat[name][[1, 2]] == 0.0), name
    assert np.all(cat["b0_flux_fpfs1_err"][[0, 3]] > 0.0)


@pytest.mark.parametrize("spectral", [False, True])
def test_native_per_source_psf(spectral):
    """A native PSF model that returns the band's stamp everywhere gives
    the constant-PSF result, and a PSF correction through the model equals
    the corrected stamp (flux_gauss stays on the uncorrected PSF)."""
    cfg = F.FpfsConfig(sigma_shapelets1=FLOOR, kernel_size_from="fpfs")
    bands, det = _scene(
        cfg, e=(0.15, -0.1), noise=NOISE, seed=6, spectral=spectral
    )
    rec = _given_size(det, [0.0, 0.05, 0.1, 0.3], 0.2)
    shape = bands[0]["gal_array"].shape

    def compare(a, b, skip=()):
        checked = 0
        for name in b.dtype.names:
            if any(s in name for s in skip) or np.all(np.isnan(b[name])):
                continue
            np.testing.assert_allclose(
                a[name], b[name], rtol=1e-9,
                atol=1e-9 * np.abs(b[name]).max(), err_msg=name,
            )
            checked += 1
        assert checked > 20

    yy, xx = np.mgrid[-12:13, -12:13]
    delta = 2e-3 * np.exp(-0.5 * (xx * xx + yy * yy) / 9.0) * (
        1.0 + 0.3 * xx / 12.0
    )
    pad = np.zeros((NPIX, NPIX))
    c = NPIX // 2
    pad[c - 12:c + 13, c - 12:c + 13] = delta
    for bd in bands:
        native = dict(
            bd,
            psf_model=anacal.psf.GridPsfModel(
                stamps=np.ascontiguousarray(
                    bd["psf_array"][None, None], dtype=np.float64
                ),
                dx=float(shape[1]), dy=float(shape[0]),
            ),
            n_mask_base=np.zeros(len(det), dtype=np.float32),
        )
        ref, plain = _force(bd, rec), _force(native, rec)
        assert plain.dtype.names == ref.dtype.names
        compare(plain, ref)
        if spectral:
            continue
        corr = _force(dict(native, psf_correction=delta), rec)
        stamp = bd["psf_array"] + pad
        fixed = _force(dict(bd, psf_array=stamp / stamp.sum()), rec)
        # the mode noise is that of the cell's PSF stamp, which the
        # correction of the per-source model does not touch
        compare(corr, fixed, skip=("_err", "s2n", "gauss"))
        p = bd["base_column_name"]
        np.testing.assert_array_equal(
            corr[p + "flux_gauss1"], plain[p + "flux_gauss1"]
        )
        assert np.all(corr[p + "fpfs1_e1"] != plain[p + "fpfs1_e1"])
