#ifndef ANACAL_FPFS_FORCE_H
#define ANACAL_FPFS_FORCE_H

#include <algorithm>
#include <cstring>

#include "../psfmodel.h"
#include "../renoise.h"
#include "catalog.h"

namespace anacal {
    namespace fpfs {

    // Lower bound on the per-kernel flux uncertainty; MUST match
    // FLUX_ERR_MIN in python/anacal/fpfs.py (a noiseless image gives
    // std_m00 == 0, which would make s2n and its shear response infinite).
    inline constexpr double flux_err_min = 1e-8;

    // One finished catalog row for a single shapelet kernel: the
    // FpfsShape fields, then the columns the Python assembly used to
    // append (m00_err and the shapelet flux family: flux, dflux_dg,
    // flux_err, dflux_err_dg, s2n, ds2n_dg), in the same order.  Kept a flat
    // all-double standard-layout struct so the FpfsShape prefix can be
    // filled with one memcpy and the numpy dtype is a plain packed f8
    // record.  The layout is the same for both shape orders (see
    // ForceTask): with the 9-mode basis the 4th-order estimator q and
    // its responses (q1, q2, dq*_dg*, dm42*_dg*) are NaN.
    struct FpfsCatRow {
        double e1;
        double de1_dg1;
        double de1_dg2;
        double e2;
        double de2_dg1;
        double de2_dg2;
        double q1;
        double dq1_dg1;
        double dq1_dg2;
        double q2;
        double dq2_dg1;
        double dq2_dg2;
        double m00;
        double dm00_dg1;
        double dm00_dg2;
        double m20;
        double dm20_dg1;
        double dm20_dg2;
        double m22c;
        double dm22c_dg1;
        double dm22c_dg2;
        double m22s;
        double dm22s_dg1;
        double dm22s_dg2;
        double m42c;
        double dm42c_dg1;
        double dm42c_dg2;
        double m42s;
        double dm42s_dg1;
        double dm42s_dg2;
        double m00_err;
        double flux;
        double dflux_dg1;
        double dflux_dg2;
        double flux_err;
        double dflux_err_dg1;
        double dflux_err_dg2;
        double s2n;
        double ds2n_dg1;
        double ds2n_dg2;
    };
    static_assert(
        std::is_standard_layout<FpfsCatRow>::value &&
        std::is_standard_layout<FpfsShape>::value,
        "memcpy prefix fill requires standard layout"
    );
    static_assert(
        offsetof(FpfsCatRow, m00_err) == sizeof(FpfsShape),
        "FpfsCatRow must start with the FpfsShape fields"
    );

    // Deconvolve the shapelet filter stack by a PSF spectrum held in a
    // std::vector, writing into a reusable scratch vector: the same
    // computation as deconvolve_filter in image.cpp, made allocation-free
    // so the ForceTask per-source-PSF loop can run it with the GIL
    // released.
    inline void
    deconvolve_filter_into(
        const std::complex<double>* f_ptr,
        const std::vector<std::complex<double>>& parr,
        double scale,
        double klim,
        int nky,
        int nkx,
        int ncol,
        std::vector<std::complex<double>>& out
    ) {
        const double dky = 2.0 * M_PI / nky / scale;
        const double dkx = 2.0 * M_PI / (2 * (nkx - 1)) / scale;
        const double p0 = klim * klim;
        const double v_test = parr[0].imag();
        if ((v_test < 0 ? -v_test : v_test) > 1e-10) {
            throw std::runtime_error(
                "Input PSF image is not real in configuration space"
            );
        }
        const double min_deconv_value = min_deconv_ratio * parr[0].real();
        out.resize(
            static_cast<std::size_t>(nky) * nkx * ncol
        );
        for (int j = 0; j < nky; ++j) {
            double ky = ((j < nky / 2) ? j : (j - nky)) * dky;
            for (int i = 0; i < nkx; ++i) {
                double kx = i * dkx;
                double r2 = kx * kx + ky * ky;
                const std::size_t base =
                    (static_cast<std::size_t>(j) * nkx + i) * ncol;
                if (r2 > p0) {
                    for (int icol = 0; icol < ncol; icol++) {
                        out[base + icol] = 0;
                    }
                } else {
                    std::complex<double> val;
                    const std::complex<double>& pv = parr[
                        static_cast<std::size_t>(j) * nkx + i
                    ];
                    double abs_kval = std::abs(pv);
                    if (abs_kval < min_deconv_value) {
                        val = 1.0 / min_deconv_value;
                    } else {
                        val = 1.0 / pv;
                    }
                    for (int icol = 0; icol < ncol; icol++) {
                        out[base + icol] = f_ptr[base + icol] * val;
                    }
                }
            }
        }
        return;
    };

    // Forced FPFS measurement for one shapelet kernel, structured like
    // task::Task: configuration in the constructor, then process_image
    // takes the image plus detected positions and returns the finished
    // catalog, with the whole per-source loop running with the GIL
    // released (the covariance scalar std_m00 stays a Python-side input:
    // it is one number per (PSF, kernel, variance) and its numpy
    // pairwise-summed integrals would not be bit-identical if ported).
    //
    // ``psf_array`` is a single (ny, nx) stamp used for every source
    // (the per-cell PSF).  A spatially varying PSF comes exclusively
    // through ``psf_model`` (psfmodel::PerSourcePsf -- coadd or stamp
    // grid), drawn inside the GIL-released loop: pre-drawn Python
    // stamp stacks are not supported.
    //
    // The output columns are named by the CALLER: ``out_dtype`` is a
    // packed all-float64 numpy dtype whose fields are the final column
    // names (kernel token and band prefix included), so no rename ever
    // happens downstream.  Field order is fixed by FpfsCatRow.
    //
    // The shape order is set by the filter stack: 9 modes (through
    // M44: m00, m20, m22c/s, m40, m42c/s, m44c/s) give the 2nd-order
    // estimator e = m22 / (m00 + c0) with its full response and the
    // trace-size response dm20/dg = -sqrt(6) m42, while q and its
    // responses are NaN; 12 modes (plus m60, m64c/s) add the 4th-order
    // estimator q = m42 / (m00 + c0) and its response.  The 9 measured
    // modes are identical between the two.
    // Option-2 (spectral renoising) noise filters from the deconvolved
    // data filter fg = chi / p (nky x nkx x ncol, contiguous): 3 * ncol
    // columns [eta0, tau1, tau2] * fg applied to the transform of the pure-noise
    // cutout eps', plus the filler filter rho * fg applied to the
    // transform of the second realization eps''.  The kernels are those
    // of the CELL (symmetrized once per call with the per-cell PSF,
    // shared with the detection stage); fg alone follows the source
    // PSF.  They are half-plane (n, n / 2 + 1) arrays on the cutout
    // grid, so their layout is that of fg.
    inline void
    spectral_noise_filters(
        const std::complex<double>* fg,
        int nky,
        int nkx,
        int ncol,
        const renoise::RenoiseKernels& rk,
        std::vector<std::complex<double>>& add,
        // the filler filter rho * fg, applied to the transform of the
        // SECOND noise realization eps'' (the filler is applied in
        // Fourier space; the image itself carries no filler)
        std::vector<std::complex<double>>& addrho
    ) {
        if ((rk.n != nky) || (renoise::half_width(rk.n) != nkx)) {
            throw std::runtime_error(
                "FPFS Error: renoise kernels are on a " +
                std::to_string(rk.n) + " grid but the stamp is " +
                std::to_string(nky)
            );
        }
        const std::size_t nf = static_cast<std::size_t>(nky) * nkx;
        const std::size_t nc = static_cast<std::size_t>(ncol);
        add.resize(nf * 3 * nc);
        addrho.resize(nf * nc);
        for (std::size_t idx = 0; idx < nf; ++idx) {
            const std::complex<double>* f = fg + idx * nc;
            std::complex<double>* a = add.data() + idx * 3 * nc;
            std::complex<double>* ar = addrho.data() + idx * nc;
            for (std::size_t c = 0; c < nc; ++c) {
                a[c] = f[c] * rk.eta0[idx];
                a[nc + c] = f[c] * rk.tau1[idx];
                a[2 * nc + c] = f[c] * rk.tau2[idx];
                ar[c] = f[c] * rk.rho[idx];
            }
        }
        return;
    };

    // The assigned response: the moments of tau_j * noise enter the
    // shear derivatives of the modes directly.
    inline void
    add_assigned_response(
        FpfsShapeletsResponse& dg,
        const FpfsShapelets& k1,
        const FpfsShapelets& k2
    ) {
        dg.dm00_dg1 += k1.m00;
        dg.dm20_dg1 += k1.m20;
        dg.dm22c_dg1 += k1.m22c;
        dg.dm22s_dg1 += k1.m22s;
        dg.dm42c_dg1 += k1.m42c;
        dg.dm42s_dg1 += k1.m42s;
        dg.dm00_dg2 += k2.m00;
        dg.dm20_dg2 += k2.m20;
        dg.dm22c_dg2 += k2.m22c;
        dg.dm22s_dg2 += k2.m22s;
        dg.dm42c_dg2 += k2.m42c;
        dg.dm42s_dg2 += k2.m42s;
        return;
    };

    // One finished row of the per-source-size kernel: the FpfsCatRow
    // fields, then the source's kernel size and its shear response.
    struct DirectCatRow {
        FpfsCatRow base;
        double sigma;
        double dsigma_dg1;
        double dsigma_dg2;
    };
    static_assert(
        std::is_standard_layout<DirectCatRow>::value &&
        offsetof(DirectCatRow, sigma) == sizeof(FpfsCatRow),
        "DirectCatRow must start with the FpfsCatRow fields"
    );

    // Extra flux-only kernels ("flux_gauss") measured in the SAME pass
    // as a fixed kernel: each is a full shapelet basis (nky, nkx, ncol)
    // of its own size, applied to the same transforms of the
    // deconvolved cutout (and of the noise stamps), of which only m00
    // and its shear response are kept and converted with
    // ``m00_to_flux`` at (sigma_k, flux_sigma_psf).  The row of the
    // fixed kernel is then the FpfsCatRow fields followed by one
    // FluxFamily per extra kernel.
    struct FluxFamily {
        double flux;
        double dflux_dg1;
        double dflux_dg2;
        double flux_err;
        double s2n;
        double ds2n_dg1;
        double ds2n_dg2;
    };
    static_assert(
        std::is_standard_layout<FluxFamily>::value &&
        sizeof(FluxFamily) == 7 * sizeof(double),
        "FluxFamily must be a packed f8 record"
    );
    inline constexpr int flux_kernels_max = 4;
    using FluxFilter = py::array_t<std::complex<double>, py::array::c_style>;

    // Modes measured with one kernel and their derivative with respect
    // to the kernel size (zero for a fixed kernel).
    struct ModesDs {
        FpfsShapelets v;
        FpfsShapelets ds;
    };

    // ------------------------------------------------------------------
    // Per-source kernel (sigma^2 = 2 sigma_PSF^2 + sigma_g^2, see
    // anacal.fpfs.kernel_sigma): the shapelet basis is EVALUATED at the
    // source's own width, with its analytic derivative along
    // t = sigma^2 on the same Fourier support -- no table of widths, no
    // interpolation.
    //
    // With x = k^2 t (k in 1 / arcsec) and g = exp(-x / 2) / npix^2
    // inside the cutoff, the modes are (compute_shapelet_modes)
    //   m00 = g                         m20 = (1 - x) g
    //   m22 = -(x / sqrt2) g e^{2i phi} m40 = (1 - 2x + x^2 / 2) g
    //   m42 = -(3 - x) x g e^{2i phi} / sqrt6
    //   m44 = x^2 g e^{4i phi} / sqrt24
    //   m60 = (1 - 3x + 3x^2/2 - x^3/6) g
    //   m64 = (5 - x) x^2 g e^{4i phi} / sqrt120
    // (c = real part, s = imaginary part), and for a radial factor
    // p(x) exp(-x / 2) the derivative along t at fixed k is
    //   (x / t) (p'(x) - p(x) / 2) exp(-x / 2) .
    // ------------------------------------------------------------------
    struct DirectGrid {
        int nky;
        int nkx;
        double norm;                 // 1 / npix^2
        std::vector<double> r2;      // k^2, pixel-frequency units
        std::vector<double> c2, s2, c4, s4;   // cos / sin of 2 phi, 4 phi
        std::vector<unsigned char> inside;

        DirectGrid(int npix, double kmax_pix)
            : nky(npix), nkx(npix / 2 + 1),
              norm(1.0 / (static_cast<double>(npix) * npix))
        {
            const std::vector<double> xfreq = detail::make_rfftfreq(npix);
            const std::vector<double> yfreq = detail::make_fftfreq(npix);
            const std::size_t nf = static_cast<std::size_t>(nky) * nkx;
            r2.resize(nf);
            c2.resize(nf);
            s2.resize(nf);
            c4.resize(nf);
            s4.resize(nf);
            inside.resize(nf);
            const double kmax2 = kmax_pix * kmax_pix;
            for (int j = 0; j < nky; ++j) {
                const double ky = yfreq[j];
                for (int i = 0; i < nkx; ++i) {
                    const double kx = xfreq[i];
                    const std::size_t idx =
                        static_cast<std::size_t>(j) * nkx + i;
                    const double rr = kx * kx + ky * ky;
                    r2[idx] = rr;
                    inside[idx] = (rr <= kmax2) ? 1 : 0;
                    double c = 0.0, sn = 0.0;
                    if (rr > 0.0) {
                        const double inv_r = 1.0 / std::sqrt(rr);
                        c = kx * inv_r;
                        sn = ky * inv_r;
                    }
                    c2[idx] = c * c - sn * sn;
                    s2[idx] = 2.0 * c * sn;
                    c4[idx] = c2[idx] * c2[idx] - s2[idx] * s2[idx];
                    s4[idx] = 2.0 * c2[idx] * s2[idx];
                }
            }
        };
    };

    // The basis at width ``sigma`` [arcsec] and its derivative along
    // t = sigma^2: ``out`` is (nky, nkx, 2 ncol) contiguous, the ncol
    // modes (field order of FpfsShapelets) then their ncol derivatives.
    inline void
    direct_shapelet_stack(
        const DirectGrid& g,
        int ncol,
        double scale,
        double sigma,
        std::vector<std::complex<double>>& out
    ) {
        if ((ncol != 9) && (ncol != 12)) {
            throw std::runtime_error(
                "FPFS Error: expected the 9-mode or 12-mode shapelet basis."
            );
        }
        const std::size_t nf = static_cast<std::size_t>(g.nky) * g.nkx;
        const std::size_t nc2 = 2 * static_cast<std::size_t>(ncol);
        out.resize(nf * nc2);
        const double t = sigma * sigma;
        const double xfac = t / (scale * scale);
        const double isq2 = 1.0 / std::sqrt(2.0);
        const double isq6 = 1.0 / std::sqrt(6.0);
        const double isq24 = 1.0 / std::sqrt(24.0);
        const double isq120 = 1.0 / std::sqrt(120.0);
        double v[12], d[12];
        for (std::size_t idx = 0; idx < nf; ++idx) {
            std::complex<double>* o = out.data() + idx * nc2;
            if (!g.inside[idx]) {
                for (std::size_t c = 0; c < nc2; ++c) {
                    o[c] = 0.0;
                }
                continue;
            }
            const double x = g.r2[idx] * xfac;
            const double gg = std::exp(-0.5 * x) * g.norm;
            // derivative prefactor (x / t) exp(-x / 2) / npix^2
            const double gd = gg * x / t;
            const double x2 = x * x;
            const double x3 = x2 * x;
            const double c2 = g.c2[idx], s2 = g.s2[idx];
            const double c4 = g.c4[idx], s4 = g.s4[idx];
            // radial parts p and (p' - p / 2)
            const double p22 = -x * isq2;
            const double q22 = (x - 2.0) * 0.5 * isq2;
            const double p42 = -(3.0 - x) * x * isq6;
            const double q42 = (-3.0 + 3.5 * x - 0.5 * x2) * isq6;
            const double p44 = x2 * isq24;
            const double q44 = (2.0 * x - 0.5 * x2) * isq24;
            v[0] = gg;
            d[0] = -0.5 * gd;
            v[1] = (1.0 - x) * gg;
            d[1] = 0.5 * (x - 3.0) * gd;
            v[2] = p22 * c2 * gg;
            d[2] = q22 * c2 * gd;
            v[3] = p22 * s2 * gg;
            d[3] = q22 * s2 * gd;
            v[4] = (1.0 - 2.0 * x + 0.5 * x2) * gg;
            d[4] = (-2.5 + 2.0 * x - 0.25 * x2) * gd;
            v[5] = p42 * c2 * gg;
            d[5] = q42 * c2 * gd;
            v[6] = p42 * s2 * gg;
            d[6] = q42 * s2 * gd;
            v[7] = p44 * c4 * gg;
            d[7] = q44 * c4 * gd;
            v[8] = p44 * s4 * gg;
            d[8] = q44 * s4 * gd;
            if (ncol == 12) {
                const double p64 = (5.0 - x) * x2 * isq120;
                const double q64 = (10.0 * x - 5.5 * x2 + 0.5 * x3) * isq120;
                v[9] = (1.0 - 3.0 * x + 1.5 * x2 - x3 / 6.0) * gg;
                d[9] = (-3.5 + 4.5 * x - 1.25 * x2 + x3 / 12.0) * gd;
                v[10] = p64 * c4 * gg;
                d[10] = q64 * c4 * gd;
                v[11] = p64 * s4 * gg;
                d[11] = q64 * s4 * gd;
            }
            for (int c = 0; c < ncol; ++c) {
                o[c] = v[c];
                o[ncol + c] = d[c];
            }
        }
        return;
    };

    // The basis and its t-derivative as a numpy array (nky, nkx,
    // 2 ncol), for tests and for the Python noise sums.
    inline py::array_t<std::complex<double>>
    direct_shapelets(
        int npix, int ncol, double scale, double sigma, double kmax_pix
    ) {
        const DirectGrid g(npix, kmax_pix);
        std::vector<std::complex<double>> buf;
        direct_shapelet_stack(g, ncol, scale, sigma, buf);
        py::array_t<std::complex<double>> out({g.nky, g.nkx, 2 * ncol});
        std::copy(buf.begin(), buf.end(), out.mutable_data());
        return out;
    };

    // The per-source kernel sizes of the direct measurement and what
    // its flux uncertainty needs.
    struct DirectKernel {
        int ncol;
        const double* sig;      // per-source kernel size [arcsec]
        const double* dsig1;    // and its shear response
        const double* dsig2;
        // uncertainty of the kernel's sigma^2 [arcsec^2] and its shear
        // response; null: the size's noise is not known
        const double* serr;
        const double* dserr1;
        const double* dserr2;
        // total deconvolved noise power times the real-FFT half-plane
        // weights, (nky, nkx); the variance of a mode with kernel K is
        // sum(weight K^2) / scale^4
        const double* weight;
    };

    class ForceTask {
    private:
        ForceTask(const ForceTask&) = delete;
        ForceTask& operator=(const ForceTask&) = delete;
        double fft_ratio;
    public:
        int npix;
        double scale;
        double sigma_arcsec;
        double klim;
        double c0;
        // Reconvolution PSF width of the m00 -> flux conversion
        // (``m00_to_flux``); <= 0 is the symmetric split
        // sigma_arcsec / sqrt(2).
        double sigma_psf;

        ForceTask(
            int npix,
            double scale,
            double sigma_arcsec,
            double klim,
            double c0,
            double sigma_psf = -1.0
        ) : npix(npix), scale(scale), sigma_arcsec(sigma_arcsec),
            klim(klim), c0(c0), sigma_psf(sigma_psf)
        {
            if ((sigma_arcsec <= 0) || (sigma_arcsec > 5.0)) {
                throw std::runtime_error(
                    "FPFS Error: invalid input sigma_arcsec"
                );
            }
            check_sigma_psf(sigma_arcsec, sigma_psf);
            this->fft_ratio = 1.0 / scale / scale;
        };

        // Fixed kernel: ``filter_image`` is the (nky, nkx, ncol) basis
        // of the kernel ``sigma_arcsec``.
        py::array
        process_image(
            const py::array_t<pixel_t>& gal_array,
            const py::array_t<double>& psf_array,
            const py::array_t<std::complex<double>>& filter_image,
            const py::array_t<Position>& det,
            double std_m00,
            const py::object& out_dtype,
            const std::optional<py::array_t<pixel_t>>& noise_array=std::nullopt,
            // second, independent noise realization eps'' (spectral
            // renoising): the spin-2 filler rho * eps'' is applied in
            // Fourier space per stamp; the image carries no filler
            const std::optional<py::array_t<pixel_t>>& noise2_array=std::nullopt,
            // Per-source mask flags + threshold: sources with
            // n_mask_base > n_mask_base_max are SKIPPED -- their output
            // rows are zero-filled, keeping the catalog row-aligned
            // with ``det``.  The psf_invalid_mask_value sentinel (1.0,
            // "PSF invalid in some band") skips ALWAYS, threshold or
            // not: a source without a usable PSF anywhere is dropped
            // from every band, not only from the band that found out.
            const std::optional<
                py::array_t<float, py::array::c_style>
            >& n_mask_base=std::nullopt,
            const std::optional<double>& n_mask_base_max=std::nullopt,
            // Native per-source PSF: stamps are drawn INSIDE the
            // GIL-released loop by the model (no Python per-galaxy
            // drawing), and a source outside the model's coverage is
            // skipped with n_mask_base set to 1.0 in place (the array
            // must then be a writable int32 array).  ``det`` positions
            // are local image coordinates; the offsets map them into
            // the model's frame (the exposure bbox minimum).
            const std::shared_ptr<psfmodel::PerSourcePsf>& psf_model=nullptr,
            double psf_offset_x=0.0,
            double psf_offset_y=0.0,
            // Spectral renoising (Option 2): one NoiseSpectrum on the
            // npix grid plus (c, delta).  Null: the rotated-noise
            // correction (Option 1) whenever noise_array is given.
            const renoise::Setup* renoise=nullptr,
            // Extra flux-only kernels (see FluxFamily): their bases
            // (each (nky, nkx, ncol) like filter_image), mode-noise
            // scalars, kernel sizes and the shared reconvolution PSF
            // width of their flux conversion.  out_dtype must then
            // carry 7 more f8 fields per kernel after the FpfsCatRow
            // ones.
            const std::vector<FluxFilter>& flux_filters = {},
            const std::vector<double>& flux_std_m00 = {},
            const std::vector<double>& flux_sigmas = {},
            double flux_sigma_psf = -1.0,
            // Correction of the native per-source PSF: every drawn stamp
            // (resized to npix x npix) gets psf_delta (npix x npix, the
            // average PSF residual) added and is normalised to unit sum
            // before the deconvolution.  Needs psf_model.
            const std::optional<
                py::array_t<double, py::array::c_style>
            >& psf_delta=std::nullopt
        ) {
            if (filter_image.ndim() != 3) {
                throw std::runtime_error(
                    "FPFS Error: Input filter image must be 3-dimensional."
                );
            }
            return this->run(
                &filter_image,
                gal_array, psf_array, det, std_m00, out_dtype,
                noise_array, noise2_array, n_mask_base, n_mask_base_max,
                psf_model, psf_offset_x, psf_offset_y, renoise,
                flux_filters, flux_std_m00, flux_sigmas, flux_sigma_psf,
                psf_delta
            );
        };

        // Direct kernel: every source is measured with its own kernel
        // size ``sigma`` (shear response dsigma_dg), the basis being
        // evaluated at that size with its analytic size derivative (see
        // direct_shapelet_stack) -- no table, no interpolation.  The
        // rows are DirectCatRow.  A source whose ``sigma`` is not a
        // positive finite number is skipped (zero-filled row).
        //
        // The flux is F = A(t) m00 with t = sigma^2 and
        // A = 4 pi (t - sigma_psf^2) (m00_to_flux at the task's
        // sigma_psf).  Its variance is that at the given size plus that
        // of the size,
        //   A^2 G + (dF/dt)^2 sigma2_err^2 ,
        //   G = sum(W K00(sigma)^2) / scale^4 ,   W = ``noise_weight`` ,
        //   dF/dt = 4 pi [m00 - (t - sigma_psf^2) (m00 - m20) / (2 t)] ,
        // without the covariance of the two, which vanishes for a
        // Gaussian galaxy and PSF in white noise.  The shear responses of
        // flux, flux_err and s2n carry the size's response.  Without
        // ``sigma2_err`` the second term is left out and dflux_err_dg is
        // set to zero; s2n keeps its exact response.
        //
        // The extra flux-only kernels (see process_image) are fixed and
        // ride along.
        py::array
        process_image_direct(
            const py::array_t<pixel_t>& gal_array,
            const py::array_t<double>& psf_array,
            int ncol,
            const py::array_t<double, py::array::c_style>& sigma,
            const py::array_t<double, py::array::c_style>& dsigma_dg1,
            const py::array_t<double, py::array::c_style>& dsigma_dg2,
            const py::array_t<Position>& det,
            const py::object& out_dtype,
            const py::array_t<double, py::array::c_style>& noise_weight,
            // (3, nrow): the uncertainty of sigma^2 [arcsec^2] and its
            // responses to g1 and g2
            const std::optional<
                py::array_t<double, py::array::c_style>
            >& sigma2_err=std::nullopt,
            const std::optional<py::array_t<pixel_t>>& noise_array=std::nullopt,
            const std::optional<py::array_t<pixel_t>>& noise2_array=std::nullopt,
            const std::optional<
                py::array_t<float, py::array::c_style>
            >& n_mask_base=std::nullopt,
            const std::optional<double>& n_mask_base_max=std::nullopt,
            const std::shared_ptr<psfmodel::PerSourcePsf>& psf_model=nullptr,
            double psf_offset_x=0.0,
            double psf_offset_y=0.0,
            const renoise::Setup* renoise=nullptr,
            const std::vector<FluxFilter>& flux_filters = {},
            const std::vector<double>& flux_std_m00 = {},
            const std::vector<double>& flux_sigmas = {},
            double flux_sigma_psf = -1.0,
            const std::optional<
                py::array_t<double, py::array::c_style>
            >& psf_delta=std::nullopt
        ) {
            if ((ncol != 9) && (ncol != 12)) {
                throw std::runtime_error(
                    "FPFS Error: expected the 9-mode (through m44) or "
                    "12-mode (through m64) shapelet basis."
                );
            }
            const ssize_t nrow = det.shape(0);
            if ((sigma.ndim() != 1) || (sigma.shape(0) != nrow) ||
                (dsigma_dg1.ndim() != 1) || (dsigma_dg1.shape(0) != nrow) ||
                (dsigma_dg2.ndim() != 1) || (dsigma_dg2.shape(0) != nrow)) {
                throw std::runtime_error(
                    "FPFS Error: sigma, dsigma_dg1, dsigma_dg2 must hold "
                    "one value per source."
                );
            }
            if ((noise_weight.ndim() != 2) ||
                (noise_weight.shape(0) != npix) ||
                (noise_weight.shape(1) != npix / 2 + 1)) {
                throw std::runtime_error(
                    "FPFS Error: noise_weight must be (npix, npix / 2 + 1)."
                );
            }
            const double* serr = nullptr;
            if (sigma2_err.has_value()) {
                if ((sigma2_err->ndim() != 2) ||
                    (sigma2_err->shape(0) != 3) ||
                    (sigma2_err->shape(1) != nrow)) {
                    throw std::runtime_error(
                        "FPFS Error: sigma2_err must be (3, number of "
                        "sources)."
                    );
                }
                serr = sigma2_err->data();
            }
            DirectKernel dk{
                ncol, sigma.data(), dsigma_dg1.data(), dsigma_dg2.data(),
                serr, serr ? serr + nrow : nullptr,
                serr ? serr + 2 * nrow : nullptr,
                noise_weight.data()
            };
            return this->run(
                nullptr,
                gal_array, psf_array, det, 0.0, out_dtype,
                noise_array, noise2_array, n_mask_base, n_mask_base_max,
                psf_model, psf_offset_x, psf_offset_y, renoise,
                flux_filters, flux_std_m00, flux_sigmas, flux_sigma_psf,
                psf_delta, &dk
            );
        };

    private:
        // The measurement proper, shared by the fixed and the per-source
        // kernel.  ``filt`` is the (nky, nkx, ncol) basis of the fixed
        // kernel, null with ``dk`` set.
        py::array
        run(
            const py::array* filt,
            const py::array_t<pixel_t>& gal_array,
            const py::array_t<double>& psf_array,
            const py::array_t<Position>& det,
            double std_m00,
            const py::object& out_dtype,
            const std::optional<py::array_t<pixel_t>>& noise_array,
            const std::optional<py::array_t<pixel_t>>& noise2_array,
            const std::optional<
                py::array_t<float, py::array::c_style>
            >& n_mask_base,
            const std::optional<double>& n_mask_base_max,
            const std::shared_ptr<psfmodel::PerSourcePsf>& psf_model,
            double psf_offset_x,
            double psf_offset_y,
            const renoise::Setup* renoise,
            const std::vector<FluxFilter>& flux_filters,
            const std::vector<double>& flux_std_m00,
            const std::vector<double>& flux_sigmas,
            double flux_sigma_psf,
            const std::optional<
                py::array_t<double, py::array::c_style>
            >& psf_delta,
            // per-source kernel (process_image_direct)
            const DirectKernel* dk = nullptr
        ) {
            const bool direct = (dk != nullptr);
            const int n_flux = static_cast<int>(flux_filters.size());
            if (n_flux > flux_kernels_max) {
                throw std::runtime_error(
                    "FPFS Error: at most " +
                    std::to_string(flux_kernels_max) + " extra flux kernels."
                );
            }
            if ((static_cast<int>(flux_std_m00.size()) != n_flux) ||
                (static_cast<int>(flux_sigmas.size()) != n_flux)) {
                throw std::runtime_error(
                    "FPFS Error: flux_filters, flux_std_m00 and flux_sigmas "
                    "must have one entry per extra flux kernel."
                );
            }
            const int nky = direct ? npix
                : static_cast<int>(filt->shape(0));
            const int nkx = direct ? (npix / 2 + 1)
                : static_cast<int>(filt->shape(1));
            const int ncol = direct ? dk->ncol
                : static_cast<int>(filt->shape(2));
            // filter columns: the direct kernel carries every
            // mode's size derivative next to the mode
            const int ncol_f = direct ? 2 * ncol : ncol;
            if ((ncol != 9) && (ncol != 12)) {
                throw std::runtime_error(
                    "FPFS Error: expected the 9-mode (through m44) or "
                    "12-mode (through m64) shapelet basis."
                );
            }
            // 4th-order estimator available only with m60, m64c, m64s
            const bool fourth_order = (ncol == 12);
            const std::complex<double>* flux_filt_ptr[flux_kernels_max] = {
                nullptr, nullptr, nullptr, nullptr
            };
            double flux_factor[flux_kernels_max] = {0.0, 0.0, 0.0, 0.0};
            double flux_err_k[flux_kernels_max] = {0.0, 0.0, 0.0, 0.0};
            for (int k = 0; k < n_flux; ++k) {
                const FluxFilter& ff = flux_filters[k];
                if ((ff.ndim() != 3) || (ff.shape(0) != nky) ||
                    (ff.shape(1) != nkx) || (ff.shape(2) != ncol)) {
                    throw std::runtime_error(
                        "FPFS Error: every extra flux kernel basis must "
                        "have the shape of filter_image."
                    );
                }
                check_sigma_psf(flux_sigmas[k], flux_sigma_psf);
                flux_filt_ptr[k] = ff.data();
                flux_factor[k] = m00_to_flux(
                    1.0, flux_sigmas[k], flux_sigma_psf
                );
                flux_err_k[k] = std::max(
                    m00_to_flux(flux_std_m00[k], flux_sigmas[k], flux_sigma_psf),
                    flux_err_min
                );
            }
            constexpr double qnan = std::numeric_limits<double>::quiet_NaN();
            const std::size_t nf = static_cast<std::size_t>(nky) * nkx;
            // Per-source PSFs come exclusively from ``psf_model``
            // (drawn natively inside the loop below); everything else
            // shares the single 2-D ``psf_array`` stamp.
            const bool native_psf = (psf_model != nullptr);
            if (det.ndim() != 1) {
                throw std::runtime_error(
                    "FPFS Error: det must be a 1-D (y, x) record array."
                );
            }
            const ssize_t nrow = det.shape(0);
            if (psf_array.ndim() != 2) {
                // Pre-drawn per-source stamp stacks are NOT supported:
                // per-source PSFs come exclusively from ``psf_model``
                // (drawn natively inside the loop); otherwise a single
                // 2-D per-cell stamp is used for every source.
                throw std::runtime_error(
                    "FPFS Error: psf_array must be a single 2-D stamp; "
                    "per-source PSFs are provided via psf_model."
                );
            }
            // Per-source PSF correction (see process_image): pointers taken
            // here, under the GIL, and only read inside the loop.
            const double* delta = nullptr;
            if (psf_delta.has_value()) {
                if (!native_psf) {
                    throw std::runtime_error(
                        "FPFS Error: the per-source PSF correction needs "
                        "a native psf_model."
                    );
                }
                if ((psf_delta->ndim() != 2) ||
                    (psf_delta->shape(0) != npix) ||
                    (psf_delta->shape(1) != npix)) {
                    throw std::runtime_error(
                        "FPFS Error: psf_delta must be npix x npix."
                    );
                }
                delta = psf_delta->data();
            }
            const bool do_mask_cut = (
                n_mask_base.has_value() && n_mask_base_max.has_value()
            );
            if (n_mask_base.has_value() && n_mask_base->shape(0) != nrow) {
                throw std::runtime_error(
                    "FPFS Error: n_mask_base must hold one value per source."
                );
            }
            if (!direct && native_psf &&
                !(filt->flags() & py::array::c_style)) {
                throw std::runtime_error(
                    "FPFS Error: filter image must be C-contiguous."
                );
            }

            // The caller supplies the FINAL column names; only the packed
            // all-f8 layout of FpfsCatRow / DirectCatRow is fixed here.
            const py::dtype dt = py::dtype::from_args(out_dtype);
            const ssize_t base_size = direct
                ? static_cast<ssize_t>(sizeof(DirectCatRow))
                : static_cast<ssize_t>(sizeof(FpfsCatRow));
            const ssize_t row_size = base_size
                + static_cast<ssize_t>(n_flux) * sizeof(FluxFamily);
            if (dt.itemsize() != row_size) {
                throw std::runtime_error(
                    "FPFS Error: out_dtype does not match the catalog row."
                );
            }
            py::array out(dt, nrow);
            char* rows = static_cast<char*>(out.mutable_data());

            ImageLease lease(npix, npix, scale, true);
            Image& img_obj = lease.get();
            const bool has_noise = noise_array.has_value();
            const bool spectral = (renoise != nullptr);
            if (spectral) {
                if (!has_noise) {
                    throw std::runtime_error(
                        "FPFS Error: spectral renoising needs a noise image"
                    );
                }
                if (!noise2_array.has_value()) {
                    throw std::runtime_error(
                        "FPFS Error: spectral renoising needs a second "
                        "noise image (the filler realization eps'')"
                    );
                }
                if (renoise->spectra.size() != 1) {
                    throw std::runtime_error(
                        "FPFS Error: the renoise setup must hold exactly one "
                        "noise spectrum (the band being measured)"
                    );
                }
                if (renoise->spectra[0].n != npix) {
                    throw std::runtime_error(
                        "FPFS Error: the noise spectrum is on a " +
                        std::to_string(renoise->spectra[0].n) +
                        " grid but the stamp is " + std::to_string(npix)
                    );
                }
                if (renoise->spectra[0].symmetrized) {
                    throw std::runtime_error(
                        "FPFS Error: the renoise setup needs the raw "
                        "noise spectrum (make_noise_spectrum); the "
                        "symmetrization is per cell, here"
                    );
                }
            }
            // Option-2 combined filters [eta0, tau1, tau2] * fg and
            // rho * fg.  With a constant PSF and a fixed kernel they are
            // formed once, before the loop; with a native per-source PSF
            // model or a per-source kernel only this recombination with
            // the per-source fg = chi / p runs inside the loop -- a
            // multiplication pass, no kernel construction (the kernels
            // are rk_cell, fixed per call).
            std::vector<std::complex<double>> fimg_add;
            std::vector<std::complex<double>> fimg_rho;
            // the same for every extra flux kernel
            py::array_t<std::complex<double>> flux_fg[flux_kernels_max];
            py::array_t<std::complex<double>> flux_fn[flux_kernels_max];
            std::vector<std::complex<double>> flux_add[flux_kernels_max];
            std::vector<std::complex<double>> flux_rho[flux_kernels_max];

            // Spectral kernels of the CELL, built ONCE per call: the raw
            // spectrum is symmetrized with the per-cell ``psf_array`` --
            // the same PSF the detection stage used -- for the
            // constant-PSF and the per-source-PSF paths alike.  The
            // renoising fields rho * eps'' and eta_0 * eps' are part of
            // the image (one realization, the cell's), so their kernels
            // must not follow the source PSF; only the deconvolution
            // filter fg = chi / p is per source, exactly as for the
            // data pixels.
            renoise::RenoiseKernels rk_cell;
            if (spectral) {
                rk_cell = renoise::make_renoise_kernels(
                    renoise->spectra[0], psf_array, klim,
                    renoise->c, renoise->delta, true,
                    renoise->noise_rotated
                );
            }

            // Constant-PSF filters: data filter from the PSF, noise
            // filter from the PSF rotated 90 degrees in Fourier space.
            // ONE transform serves both -- draw_f() has already copied
            // the result out, so rotate90_f() can turn the buffer into
            // the rotated version in place.  (For a per-source PSF the
            // filters are rebuilt inside the loop instead.)
            py::array_t<std::complex<double>> fimg_g;
            py::array_t<std::complex<double>> fimg_n;
            const std::complex<double>* filt_ptr = direct ? nullptr :
                static_cast<const std::complex<double>*>(filt->data());
            // direct kernel: the constant PSF's transform (and its
            // rotated copy) are kept; the per-source basis is deconvolved
            // by them inside the loop
            std::vector<std::complex<double>> parr_c;
            std::vector<std::complex<double>> parr_nc;
            std::optional<DirectGrid> dgrid;
            if (direct) {
                dgrid.emplace(npix, klim * scale);
            }
            if (!native_psf) {
                img_obj.set_r(psf_array, false);
                img_obj.fft();
                const py::array_t<std::complex<double>> parr =
                    img_obj.draw_f();
                if (direct) {
                    parr_c = img_obj.draw_f_vec();
                } else {
                    fimg_g = deconvolve_filter(
                        py::reinterpret_borrow<
                            py::array_t<std::complex<double>>
                        >(*filt), parr, scale, klim
                    );
                }
                for (int k = 0; k < n_flux; ++k) {
                    flux_fg[k] = deconvolve_filter(
                        flux_filters[k], parr, scale, klim
                    );
                }
                if (has_noise && !spectral) {
                    img_obj.rotate90_f();
                    const py::array_t<std::complex<double>> parr_n =
                        img_obj.draw_f();
                    if (direct) {
                        parr_nc = img_obj.draw_f_vec();
                    } else {
                        fimg_n = deconvolve_filter(
                            py::reinterpret_borrow<
                                py::array_t<std::complex<double>>
                            >(*filt), parr_n, scale, klim
                        );
                    }
                    for (int k = 0; k < n_flux; ++k) {
                        flux_fn[k] = deconvolve_filter(
                            flux_filters[k], parr_n, scale, klim
                        );
                    }
                }
                if (spectral) {
                    // the filler filter rho * fg acts on the eps'' stamp
                    if (!direct) {
                        spectral_noise_filters(
                            fimg_g.data(), nky, nkx, ncol, rk_cell,
                            fimg_add, fimg_rho
                        );
                    }
                    for (int k = 0; k < n_flux; ++k) {
                        spectral_noise_filters(
                            flux_fg[k].data(), nky, nkx, ncol, rk_cell,
                            flux_add[k], flux_rho[k]
                        );
                    }
                }
            }
            const std::complex<double>* fg_ptr =
                (native_psf || direct) ? nullptr : fimg_g.data();
            const std::complex<double>* fn_ptr =
                (!native_psf && !direct && has_noise)
                    ? fimg_n.data() : nullptr;

            auto det_r = det.unchecked<1>();

            // Same arithmetic as the Python assembly: flux and its
            // responses use the vectorized m00_to_flux (multiply by the
            // unit-flux factor), flux_err the scalar overload.
            const double factor0 = m00_to_flux(
                1.0, this->sigma_arcsec, this->sigma_psf
            );
            const double flux_err0 = std::max(
                m00_to_flux(std_m00, this->sigma_arcsec, this->sigma_psf),
                flux_err_min
            );

            // Everything above allocates numpy arrays and so needs the
            // GIL; from here on the loop only reads the inputs through
            // unchecked accessors / raw pointers and writes into the
            // output buffer (the per-source deconvolution scratch is
            // plain C++ heap).  The braced scope ends the release BEFORE
            // the return statement touches out's refcount.
            // The writable mask pointer is acquired while the GIL is
            // still held (handle copy + writeability check); the raw
            // pointer stays valid for the whole call.
            float* mv_mut = nullptr;
            if (n_mask_base.has_value() && native_psf) {
                py::array_t<float, py::array::c_style> mv_arr =
                    *n_mask_base;
                mv_mut = mv_arr.mutable_data();
            }
            {
                ScopedGilRelease release;
                const float* mv_ptr =
                    n_mask_base.has_value() ? n_mask_base->data() : nullptr;
                const float mvmax = do_mask_cut
                    ? static_cast<float>(*n_mask_base_max) : 0.0f;
                std::vector<std::complex<double>> scratch_g;
                std::vector<std::complex<double>> scratch_n;
                std::vector<std::complex<double>> flux_scratch_g[flux_kernels_max];
                std::vector<std::complex<double>> flux_scratch_n[flux_kernels_max];
                // raw modes of the extra flux kernels: galaxy, rotated
                // noise, filler, and [added noise, tau1, tau2]
                double eg[12 * flux_kernels_max];
                double en[12 * flux_kernels_max];
                double erho[12 * flux_kernels_max];
                double ea[36 * flux_kernels_max];
                // the direct kernel's basis at the source's own size
                std::vector<std::complex<double>> dstack;
                const double inv_s4 = 1.0 / (scale * scale * scale * scale);
                std::vector<double> psf_scratch;
                if (native_psf) {
                    psf_scratch.resize(
                        static_cast<std::size_t>(npix) * npix
                    );
                }
                for (ssize_t j = 0; j < nrow; ++j) {
                    char* row_ptr = rows + j * row_size;
                    // Skip conditions.  Zero-filled rows keep the
                    // catalog aligned with the input positions.
                    //
                    // 1. The sentinel, ALWAYS and independently of any
                    //    configured threshold.  "No valid PSF model
                    //    here" is a property of the SOURCE, not of one
                    //    band: a source flagged by any band is dropped
                    //    from EVERY band, whether or not this band's
                    //    own model could have measured it.
                    // 2. n_mask_base over the configured threshold.
                    //
                    // The sentinel is 1.0, the top of the n_mask_base
                    // range, so it collides with a source whose kernel
                    // footprint lies entirely inside the mask.  That
                    // collision is harmless BY DESIGN: both readings of
                    // 1.0 mean "unusable", and both skip.
                    if (mv_ptr != nullptr &&
                        (mv_ptr[j] >= psfmodel::psf_invalid_mask_value ||
                         (do_mask_cut && mv_ptr[j] > mvmax))) {
                        std::memset(row_ptr, 0, row_size);
                        continue;
                    }
                    double sig_j = this->sigma_arcsec;
                    double dsig1 = 0.0, dsig2 = 0.0;
                    double dscale = 0.0;        // dt / dsigma, t = sigma^2
                    // the direct kernel's m00 noise and its t-derivative
                    double sG = 0.0, sGt = 0.0;
                    if (direct) {
                        sig_j = dk->sig[j];
                        dsig1 = dk->dsig1[j];
                        dsig2 = dk->dsig2[j];
                        if (!(sig_j > 0.0) || !(sig_j <= 5.0) ||
                            !std::isfinite(dsig1) || !std::isfinite(dsig2) ||
                            (dk->serr && !std::isfinite(dk->serr[j]))) {
                            // no usable size: the row is skipped
                            std::memset(row_ptr, 0, row_size);
                            continue;
                        }
                        direct_shapelet_stack(
                            *dgrid, ncol, scale, sig_j, dstack
                        );
                        // the modes come out as d / dt; d / dsigma =
                        // 2 sigma d / dt
                        dscale = 2.0 * sig_j;
                        for (std::size_t idx = 0; idx < nf; ++idx) {
                            const std::complex<double>* f =
                                dstack.data() + idx * ncol_f;
                            const double e = f[0].real();
                            const double de = f[ncol].real();
                            const double w = dk->weight[idx];
                            sG += w * e * e;
                            sGt += 2.0 * w * e * de;
                        }
                    }
                    const std::complex<double>* fg = fg_ptr;
                    const std::complex<double>* fn = fn_ptr;
                    const std::complex<double>* fsrc =
                        direct ? dstack.data() : filt_ptr;
                    const std::complex<double>* ffg[flux_kernels_max] = {
                        nullptr, nullptr, nullptr, nullptr
                    };
                    const std::complex<double>* ffn[flux_kernels_max] = {
                        nullptr, nullptr, nullptr, nullptr
                    };
                    const std::complex<double>* ffadd[flux_kernels_max] = {
                        nullptr, nullptr, nullptr, nullptr
                    };
                    const std::complex<double>* ffrho[flux_kernels_max] = {
                        nullptr, nullptr, nullptr, nullptr
                    };
                    if (!native_psf) {
                        for (int k = 0; k < n_flux; ++k) {
                            ffg[k] = flux_fg[k].data();
                            if (has_noise && !spectral) {
                                ffn[k] = flux_fn[k].data();
                            }
                        }
                    }
                    if (native_psf) {
                        // Draw the per-source PSF inside the released
                        // loop -- no Python per-galaxy drawing.  A
                        // source outside the model's coverage is the
                        // DM InvalidPsfError case: flag it 1.0 and
                        // skip.
                        const double mx = det_r(j).x + psf_offset_x;
                        const double my = det_r(j).y + psf_offset_y;
                        // contains() covers the "no input images here"
                        // case; the draw itself can still fail on a
                        // degenerate WCS linearization or an all-zero
                        // warp.  Both mean "no usable PSF for THIS
                        // source", so they are handled identically --
                        // and locally, because letting the exception
                        // escape would discard the whole cell's catalog
                        // over one pathological position.
                        bool psf_ok = psf_model->contains(mx, my);
                        if (psf_ok) {
                            try {
                                const psfmodel::Stamp stamp =
                                    psf_model->compute_image(mx, my);
                                psfmodel::resize_stamp_to(
                                    stamp, npix, psf_scratch.data()
                                );
                            } catch (const std::exception&) {
                                psf_ok = false;
                            }
                        }
                        if (!psf_ok) {
                            if (mv_mut) {
                                mv_mut[j] =
                                    psfmodel::psf_invalid_mask_value;
                            }
                            std::memset(row_ptr, 0, row_size);
                            continue;
                        }
                        if (delta != nullptr) {
                            // PSF correction of this source, normalised
                            // to unit sum.  NOTE: delta is added centred
                            // on the stamp's centre pixel (npix / 2),
                            // with no sub-pixel shift.  That matches the
                            // drawn PSF only when it is drawn at a pixel
                            // centre (mx, my integer), as for anacal
                            // detections; for a source at a fractional
                            // position compute_image shifts the PSF and
                            // delta would have to be shifted the same way.
                            if (!psfmodel::correct_psf_stamp(
                                    psf_scratch.data(),
                                    static_cast<std::size_t>(npix) * npix,
                                    delta)) {
                                if (mv_mut) {
                                    mv_mut[j] =
                                        psfmodel::psf_invalid_mask_value;
                                }
                                std::memset(row_ptr, 0, row_size);
                                continue;
                            }
                        }
                        img_obj.set_r_raw(
                            psf_scratch.data(), npix, npix, false
                        );
                        img_obj.fft();
                        const std::vector<std::complex<double>> parr =
                            img_obj.draw_f_vec();
                        deconvolve_filter_into(
                            fsrc, parr, scale, klim,
                            nky, nkx, ncol_f, scratch_g
                        );
                        fg = scratch_g.data();
                        for (int k = 0; k < n_flux; ++k) {
                            deconvolve_filter_into(
                                flux_filt_ptr[k], parr, scale, klim,
                                nky, nkx, ncol, flux_scratch_g[k]
                            );
                            ffg[k] = flux_scratch_g[k].data();
                        }
                        if (has_noise && !spectral) {
                            // same transform as above, rotated in place
                            img_obj.rotate90_f();
                            const std::vector<std::complex<double>> parr_n =
                                img_obj.draw_f_vec();
                            deconvolve_filter_into(
                                fsrc, parr_n, scale, klim,
                                nky, nkx, ncol_f, scratch_n
                            );
                            fn = scratch_n.data();
                            for (int k = 0; k < n_flux; ++k) {
                                deconvolve_filter_into(
                                    flux_filt_ptr[k], parr_n, scale, klim,
                                    nky, nkx, ncol, flux_scratch_n[k]
                                );
                                ffn[k] = flux_scratch_n[k].data();
                            }
                        }
                    }
                    if (direct && !native_psf) {
                        // constant PSF: only the basis is per source
                        deconvolve_filter_into(
                            fsrc, parr_c, scale, klim,
                            nky, nkx, ncol_f, scratch_g
                        );
                        fg = scratch_g.data();
                        if (has_noise && !spectral) {
                            deconvolve_filter_into(
                                fsrc, parr_nc, scale, klim,
                                nky, nkx, ncol_f, scratch_n
                            );
                            fn = scratch_n.data();
                        }
                    }
                    if (spectral) {
                        // per-cell kernels, per-source deconvolution: the
                        // noise fields are one fixed realization shared
                        // with the detection stage, so the kernels stay
                        // those of the cell (rk_cell, built once above)
                        // and only the filter fg = chi / p follows this
                        // source's PSF and kernel size
                        if (native_psf || direct) {
                            spectral_noise_filters(
                                fg, nky, nkx, ncol_f, rk_cell,
                                fimg_add, fimg_rho
                            );
                        }
                        if (native_psf) {
                            for (int k = 0; k < n_flux; ++k) {
                                spectral_noise_filters(
                                    ffg[k], nky, nkx, ncol, rk_cell,
                                    flux_add[k], flux_rho[k]
                                );
                            }
                        }
                        for (int k = 0; k < n_flux; ++k) {
                            ffadd[k] = flux_add[k].data();
                            ffrho[k] = flux_rho[k].data();
                        }
                    }
                    const ModesDs xg = this->measure_at(
                        img_obj, gal_array, fg, ncol, dscale,
                        det_r(j).y, det_r(j).x, ffg, n_flux, eg, direct
                    );
                    FpfsShapelets x = xg.v;
                    FpfsShapelets dxds = xg.ds;
                    FpfsShapeletsResponse dgr;
                    if (spectral) {
                        // filler: rho * eps'' in Fourier space -- it plays
                        // the role of image noise, so its modes join the
                        // image's for the value AND the analytic response
                        const ModesDs xphi = this->measure_at(
                            img_obj, *noise2_array, fimg_rho.data(),
                            ncol, dscale,
                            det_r(j).y, det_r(j).x, ffrho, n_flux, erho, direct
                        );
                        // value: image + filler + added noise; response:
                        // the analytic response of image + filler plus
                        // the assigned response of the noise
                        ModesDs xw, xk1, xk2;
                        this->measure_noise_spectral(
                            img_obj, *noise_array, fimg_add.data(),
                            ncol, dscale,
                            det_r(j).y, det_r(j).x, xw, xk1, xk2,
                            ffadd, n_flux, ea, direct
                        );
                        const FpfsShapelets xs = xg.v + xphi.v;
                        x = xs + xw.v;
                        dxds = xg.ds + xphi.ds + xw.ds;
                        dgr = measure_shapelets_dg(xs);
                        add_assigned_response(dgr, xk1.v, xk2.v);
                    } else {
                        std::optional<FpfsShapelets> yn = std::nullopt;
                        if (has_noise) {
                            const ModesDs xn = this->measure_at(
                                img_obj, *noise_array, fn,
                                ncol, dscale,
                                det_r(j).y, det_r(j).x, ffn, n_flux, en, direct
                            );
                            x = xg.v + xn.v;
                            dxds = xg.ds + xn.ds;
                            yn = xn.v;
                        }
                        dgr = measure_shapelets_dg(x, yn);
                    }
                    if (direct) {
                        // the kernel size moves with the shear: the
                        // measured value's derivative along sigma times
                        // dsigma/dg, for every mode that carries a
                        // response
                        dgr.dm00_dg1 += dxds.m00 * dsig1;
                        dgr.dm00_dg2 += dxds.m00 * dsig2;
                        dgr.dm20_dg1 += dxds.m20 * dsig1;
                        dgr.dm20_dg2 += dxds.m20 * dsig2;
                        dgr.dm22c_dg1 += dxds.m22c * dsig1;
                        dgr.dm22c_dg2 += dxds.m22c * dsig2;
                        dgr.dm22s_dg1 += dxds.m22s * dsig1;
                        dgr.dm22s_dg2 += dxds.m22s * dsig2;
                        dgr.dm42c_dg1 += dxds.m42c * dsig1;
                        dgr.dm42c_dg2 += dxds.m42c * dsig2;
                        dgr.dm42s_dg1 += dxds.m42s * dsig1;
                        dgr.dm42s_dg2 += dxds.m42s * dsig2;
                    }
                    if (!fourth_order) {
                        // dm42/dg needs m60 and m64, which the 9-mode
                        // basis does not measure (their slots are zero):
                        // the 4th-order response is undefined, not zero.
                        dgr.dm42c_dg1 = qnan;
                        dgr.dm42c_dg2 = qnan;
                        dgr.dm42s_dg1 = qnan;
                        dgr.dm42s_dg2 = qnan;
                    }
                    const FpfsShape sh = measure_fpfs_shape(
                        this->c0, x, dgr
                    );
                    FpfsCatRow& row = *reinterpret_cast<FpfsCatRow*>(row_ptr);
                    std::memcpy(&row, &sh, sizeof(FpfsShape));
                    if (!fourth_order) {
                        // dq*_dg* are already NaN through dgr; q itself
                        // is dropped too, as an estimator without a
                        // response.  m42c/s stay: they are measured and
                        // carry dm20/dg.
                        row.q1 = qnan;
                        row.q2 = qnan;
                    }
                    if (direct) {
                        // the flux factor (m00_to_flux) and the mode
                        // noise follow the source's kernel size, so both
                        // carry a dsigma/dg term
                        const double factor = m00_to_flux(
                            1.0, sig_j, this->sigma_psf
                        );
                        const double dfactor = m00_flux_dfactor(
                            sig_j, this->sigma_psf
                        );
                        const double std_j = std::sqrt(sG * inv_s4);
                        const double dstd_ds = (std_j > 0.0)
                            ? sGt * inv_s4 * dscale / (2.0 * std_j) : 0.0;
                        const double ferr_raw = std_j * factor;
                        const bool floored = !(ferr_raw > flux_err_min);
                        const double ferr = floored ? flux_err_min : ferr_raw;
                        const double dferr_ds = floored
                            ? 0.0 : (dstd_ds * factor + std_j * dfactor);
                        row.m00_err = std_j;
                        row.flux = sh.m00 * factor;
                        row.dflux_dg1 =
                            sh.dm00_dg1 * factor + sh.m00 * dfactor * dsig1;
                        row.dflux_dg2 =
                            sh.dm00_dg2 * factor + sh.m00 * dfactor * dsig2;
                        double err = ferr;
                        double derr1 = dferr_ds * dsig1;
                        double derr2 = dferr_ds * dsig2;
                        if (dk->serr != nullptr) {
                            // add the size's noise, (dF/dt) sigma2_err
                            const double t = sig_j * sig_j;
                            const double sp2 =
                                this->sigma_psf * this->sigma_psf;
                            const double b = 0.5 * (1.0 - sp2 / t);
                            const double db =
                                0.5 * sp2 / (t * t) * 2.0 * sig_j;
                            const double dm = sh.m00 - sh.m20;
                            const double ft =
                                4.0 * M_PI * (sh.m00 - b * dm);
                            const double dft1 = 4.0 * M_PI * (
                                sh.dm00_dg1
                                - b * (sh.dm00_dg1 - sh.dm20_dg1)
                                - db * dsig1 * dm
                            );
                            const double dft2 = 4.0 * M_PI * (
                                sh.dm00_dg2
                                - b * (sh.dm00_dg2 - sh.dm20_dg2)
                                - db * dsig2 * dm
                            );
                            const double es = ft * dk->serr[j];
                            const double des1 =
                                dft1 * dk->serr[j] + ft * dk->dserr1[j];
                            const double des2 =
                                dft2 * dk->serr[j] + ft * dk->dserr2[j];
                            err = std::sqrt(ferr * ferr + es * es);
                            derr1 = (ferr * derr1 + es * des1) / err;
                            derr2 = (ferr * derr2 + es * des2) / err;
                            row.dflux_err_dg1 = derr1;
                            row.dflux_err_dg2 = derr2;
                        } else {
                            row.dflux_err_dg1 = 0.0;
                            row.dflux_err_dg2 = 0.0;
                        }
                        row.flux_err = err;
                        row.s2n = row.flux / err;
                        row.ds2n_dg1 = row.dflux_dg1 / err
                            - row.flux * derr1 / (err * err);
                        row.ds2n_dg2 = row.dflux_dg2 / err
                            - row.flux * derr2 / (err * err);
                        DirectCatRow& drow =
                            *reinterpret_cast<DirectCatRow*>(row_ptr);
                        drow.sigma = sig_j;
                        drow.dsigma_dg1 = dsig1;
                        drow.dsigma_dg2 = dsig2;
                    } else {
                        row.m00_err = std_m00;
                        row.flux = sh.m00 * factor0;
                        row.dflux_dg1 = sh.dm00_dg1 * factor0;
                        row.dflux_dg2 = sh.dm00_dg2 * factor0;
                        row.flux_err = flux_err0;
                        row.dflux_err_dg1 = 0.0;
                        row.dflux_err_dg2 = 0.0;
                        row.s2n = row.flux / flux_err0;
                        row.ds2n_dg1 = row.dflux_dg1 / flux_err0;
                        row.ds2n_dg2 = row.dflux_dg2 / flux_err0;
                    }
                    // The extra flux kernels: the same value / response
                    // assembly as the fixed kernel above, of which only
                    // m00 and dm00/dg are converted (the same arithmetic
                    // as a fixed kernel of that size, so the family is
                    // identical to that kernel's).
                    for (int k = 0; k < n_flux; ++k) {
                        FpfsShapelets xk = load_modes(eg + k * ncol, ncol).v;
                        FpfsShapeletsResponse dgk;
                        if (spectral) {
                            const FpfsShapelets xphi_k = load_modes(erho + k * ncol, ncol).v;
                            const double* a = ea + k * 3 * ncol;
                            const FpfsShapelets xw_k = load_modes(a, ncol).v;
                            const FpfsShapelets xk1_k = load_modes(a + ncol, ncol).v;
                            const FpfsShapelets xk2_k = load_modes(a + 2 * ncol, ncol).v;
                            const FpfsShapelets xs_k = xk + xphi_k;
                            xk = xs_k + xw_k;
                            dgk = measure_shapelets_dg(xs_k);
                            add_assigned_response(dgk, xk1_k, xk2_k);
                        } else {
                            std::optional<FpfsShapelets> yn_k = std::nullopt;
                            if (has_noise) {
                                const FpfsShapelets xn_k = load_modes(en + k * ncol, ncol).v;
                                xk = xk + xn_k;
                                yn_k = xn_k;
                            }
                            dgk = measure_shapelets_dg(xk, yn_k);
                        }
                        FluxFamily& ff = *reinterpret_cast<FluxFamily*>(
                            row_ptr + base_size + k * sizeof(FluxFamily)
                        );
                        const double fac = flux_factor[k];
                        const double fe = flux_err_k[k];
                        ff.flux = xk.m00 * fac;
                        ff.dflux_dg1 = dgk.dm00_dg1 * fac;
                        ff.dflux_dg2 = dgk.dm00_dg2 * fac;
                        ff.flux_err = fe;
                        ff.s2n = ff.flux / fe;
                        ff.ds2n_dg1 = ff.dflux_dg1 / fe;
                        ff.ds2n_dg2 = ff.dflux_dg2 / fe;
                    }
                }
            }
            return out;
        };

        // The ncol measured modes ``buf``, in the FIRST ncol fields of
        // FpfsShapelets (the field order is that of the basis); with 9
        // modes the m60, m64c, m64s slots are zero.  A fixed kernel: the
        // size derivative is zero.
        static inline ModesDs
        load_modes(const double* buf, int ncol) {
            ModesDs out;
            out.v = FpfsShapelets{};
            out.ds = FpfsShapelets{};
            std::memcpy(&out.v, buf, sizeof(double) * ncol);
            return out;
        };

        // Direct kernel: ``buf`` holds the ncol modes, then their ncol
        // derivatives along t = sigma^2; ``dscale`` = dt / dsigma.
        static inline ModesDs
        split_direct(const double* buf, int ncol, double dscale) {
            ModesDs out;
            out.v = FpfsShapelets{};
            out.ds = FpfsShapelets{};
            double* v = reinterpret_cast<double*>(&out.v);
            double* ds = reinterpret_cast<double*>(&out.ds);
            for (int i = 0; i < ncol; ++i) {
                v[i] = buf[i];
                ds[i] = buf[ncol + i] * dscale;
            }
            return out;
        };

        // One source's modes at (y, x): the same operations as the loop
        // body of FpfsImage::measure_source.  ``fimg`` is a contiguous
        // (nky, nkx, ncol) deconvolved filter buffer.
        inline ModesDs
        measure_at(
            Image& img_obj,
            const py::array_t<pixel_t>& gal_array,
            const std::complex<double>* fimg,
            int ncol,
            double dscale,
            double y,
            double x,
            // extra fixed stacks measured on the same transform (the
            // flux kernels): raw modes, scaled, into extra_out
            const std::complex<double>* const* extra = nullptr,
            int n_extra = 0,
            double* extra_out = nullptr,
            // direct kernel: 2 ncol columns, the modes
            // then their derivatives along t; ``dscale`` = dt / dsigma
            bool direct = false
        ) const {
            const int y_index = static_cast<int>(std::round(y));
            const int x_index = static_cast<int>(std::round(x));
            const double dy = y - y_index;
            const double dx = x - x_index;
            img_obj.set_r(gal_array, x_index, y_index, false);
            img_obj.fft();
            double mm[24];
            const int ncol_f = direct ? 2 * ncol : ncol;
            img_obj.measure_into_raw(fimg, ncol_f, dy, dx, mm);
            for (int i = 0; i < ncol_f; ++i) {
                mm[i] *= this->fft_ratio;
            }
            for (int e = 0; e < n_extra; ++e) {
                double* o = extra_out + e * ncol;
                img_obj.measure_into_raw(extra[e], ncol, dy, dx, o);
                for (int i = 0; i < ncol; ++i) {
                    o[i] *= this->fft_ratio;
                }
            }
            return direct ? split_direct(mm, ncol, dscale)
                : load_modes(mm, ncol);
        };

        // Option-2 noise moments of one source from ONE transform of the
        // pure-noise cutout: the added noise and the two assigned
        // responses (3 ncol modes), same operations as
        // measure_at.
        inline void
        measure_noise_spectral(
            Image& img_obj,
            const py::array_t<pixel_t>& noise_array,
            const std::complex<double>* add,
            int ncol,
            double dscale,
            double y,
            double x,
            ModesDs& xw,
            ModesDs& xk1,
            ModesDs& xk2,
            const std::complex<double>* const* extra = nullptr,
            int n_extra = 0,
            double* extra_out = nullptr,
            bool direct = false
        ) const {
            const int y_index = static_cast<int>(std::round(y));
            const int x_index = static_cast<int>(std::round(x));
            const double dy = y - y_index;
            const double dx = x - x_index;
            img_obj.set_r(noise_array, x_index, y_index, false);
            img_obj.fft();
            // [eta0, tau1, tau2] times the filter columns
            double ma[72];
            const int nc_f = direct ? 2 * ncol : ncol;
            img_obj.measure_into_raw(add, 3 * nc_f, dy, dx, ma);
            for (int i = 0; i < 3 * nc_f; ++i) {
                ma[i] *= this->fft_ratio;
            }
            const int n3 = 3 * ncol;
            for (int e = 0; e < n_extra; ++e) {
                double* o = extra_out + e * n3;
                img_obj.measure_into_raw(extra[e], n3, dy, dx, o);
                for (int i = 0; i < n3; ++i) {
                    o[i] *= this->fft_ratio;
                }
            }
            if (direct) {
                xw = split_direct(ma, ncol, dscale);
                xk1 = split_direct(ma + nc_f, ncol, dscale);
                xk2 = split_direct(ma + 2 * nc_f, ncol, dscale);
            } else {
                xw = load_modes(ma, ncol);
                xk1 = load_modes(ma + nc_f, ncol);
                xk2 = load_modes(ma + 2 * nc_f, ncol);
            }
            return;
        };
    };

    void pyExportFpfsForce(py::module_& fpfs);
    } // namespace fpfs
}

#endif // ANACAL_FPFS_FORCE_H
