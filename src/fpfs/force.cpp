#include "anacal.h"


namespace anacal {
    namespace fpfs {

void
pyExportFpfsForce(py::module_& fpfs) {
    // Canonical FpfsCatRow field order.  Python builds the FINAL output
    // dtype from this list (kernel token + band prefix applied to the
    // names) and hands it to ForceTask.process_image, so the catalog is
    // born with the right column names -- no renaming ever happens.
    fpfs.attr("catalog_columns") = py::make_tuple(
        "e1", "de1_dg1", "de1_dg2",
        "e2", "de2_dg1", "de2_dg2",
        "q1", "dq1_dg1", "dq1_dg2",
        "q2", "dq2_dg1", "dq2_dg2",
        "m00", "dm00_dg1", "dm00_dg2",
        "m20", "dm20_dg1", "dm20_dg2",
        "m22c", "dm22c_dg1", "dm22c_dg2",
        "m22s", "dm22s_dg1", "dm22s_dg2",
        "m42c", "dm42c_dg1", "dm42c_dg2",
        "m42s", "dm42s_dg1", "dm42s_dg2",
        "m00_err",
        "flux", "dflux_dg1", "dflux_dg2",
        "flux_err", "dflux_err_dg1", "dflux_err_dg2",
        "s2n", "ds2n_dg1", "ds2n_dg2"
    );

    // FluxFamily: the block appended per extra flux kernel.
    fpfs.attr("flux_family_columns") = py::make_tuple(
        "flux", "dflux_dg1", "dflux_dg2", "flux_err",
        "s2n", "ds2n_dg1", "ds2n_dg2"
    );

    // DirectCatRow: the FpfsCatRow fields, then the per-source kernel
    // size and its shear response.
    fpfs.attr("direct_catalog_columns") = py::make_tuple(
        "e1", "de1_dg1", "de1_dg2",
        "e2", "de2_dg1", "de2_dg2",
        "q1", "dq1_dg1", "dq1_dg2",
        "q2", "dq2_dg1", "dq2_dg2",
        "m00", "dm00_dg1", "dm00_dg2",
        "m20", "dm20_dg1", "dm20_dg2",
        "m22c", "dm22c_dg1", "dm22c_dg2",
        "m22s", "dm22s_dg1", "dm22s_dg2",
        "m42c", "dm42c_dg1", "dm42c_dg2",
        "m42s", "dm42s_dg1", "dm42s_dg2",
        "m00_err",
        "flux", "dflux_dg1", "dflux_dg2",
        "flux_err", "dflux_err_dg1", "dflux_err_dg2",
        "s2n", "ds2n_dg1", "ds2n_dg2",
        "sigma", "dsigma_dg1", "dsigma_dg2"
    );

    py::class_<ForceTask>(fpfs, "ForceTask")
        .def(py::init<int, double, double, double, double, double>(),
            "Forced FPFS measurement for one shapelet kernel; the whole "
            "per-source loop (modes, noise subtraction, shear responses, "
            "flux family) runs with the GIL released and returns the "
            "finished catalog, like task.Task.process_image.",
            py::arg("npix"),
            py::arg("scale"),
            py::arg("sigma_arcsec"),
            py::arg("klim"),
            py::arg("c0"),
            py::arg("sigma_psf") = -1.0
        )
        .def("process_image", &ForceTask::process_image,
            "Measure the finished per-kernel catalog at the given "
            "positions.  psf_array is one (ny, nx) stamp (per-source "
            "PSFs come through psf_model); filter_image holds 9 modes "
            "(through m44: 2nd-order estimator, q and its responses "
            "NaN) or 12 modes (through m64: 4th-order estimator too); "
            "std_m00 is the mode-noise scalar from "
            "FpfsTask.prepare_covariance; out_dtype carries the final "
            "column names (see catalog_columns for the field order).  "
            "flux_filters / flux_std_m00 / flux_sigmas / flux_sigma_psf "
            "add flux-only kernels measured in the same pass: per kernel "
            "the 7 flux_family_columns follow the catalog_columns.  "
            "psf_delta (npix x npix, the average PSF residual) corrects "
            "the native per-source PSF: it is added to each drawn stamp, "
            "which is then normalised to unit sum.",
            py::arg("gal_array"),
            py::arg("psf_array"),
            py::arg("filter_image"),
            py::arg("det"),
            py::arg("std_m00"),
            py::arg("out_dtype"),
            py::arg("noise_array")=py::none(),
            py::arg("noise2_array")=py::none(),
            py::arg("n_mask_base")=py::none(),
            py::arg("n_mask_base_max")=py::none(),
            py::arg("psf_model")=py::none(),
            py::arg("psf_offset_x")=0.0,
            py::arg("psf_offset_y")=0.0,
            py::arg("renoise")=py::none(),
            py::arg("flux_filters")=std::vector<FluxFilter>(),
            py::arg("flux_std_m00")=std::vector<double>(),
            py::arg("flux_sigmas")=std::vector<double>(),
            py::arg("flux_sigma_psf")=-1.0,
            py::arg("psf_delta")=py::none()
        )
        .def("process_image_direct", &ForceTask::process_image_direct,
            "Per-source-kernel measurement: every source uses its own "
            "kernel size sigma (shear response dsigma_dg1/2), the basis "
            "being evaluated at that size with its analytic size "
            "derivative.  noise_weight (npix, npix / 2 + 1) is the total "
            "deconvolved noise power times the half-plane weights.  The "
            "flux is 4 pi (sigma^2 - sigma_psf^2) m00 at the task's "
            "sigma_psf, flux_err the uncertainty at the given size plus, "
            "with sigma2_err (the uncertainty of sigma^2 and its two shear "
            "responses, (3, nrow)), that of the size.  "
            "Rows follow direct_catalog_columns, plus the flux family of "
            "every extra flux kernel (see process_image); sources with a "
            "non-positive or non-finite sigma are skipped (zero rows).",
            py::arg("gal_array"),
            py::arg("psf_array"),
            py::arg("ncol"),
            py::arg("sigma"),
            py::arg("dsigma_dg1"),
            py::arg("dsigma_dg2"),
            py::arg("det"),
            py::arg("out_dtype"),
            py::arg("noise_weight"),
            py::arg("sigma2_err")=py::none(),
            py::arg("noise_array")=py::none(),
            py::arg("noise2_array")=py::none(),
            py::arg("n_mask_base")=py::none(),
            py::arg("n_mask_base_max")=py::none(),
            py::arg("psf_model")=py::none(),
            py::arg("psf_offset_x")=0.0,
            py::arg("psf_offset_y")=0.0,
            py::arg("renoise")=py::none(),
            py::arg("flux_filters")=std::vector<FluxFilter>(),
            py::arg("flux_std_m00")=std::vector<double>(),
            py::arg("flux_sigmas")=std::vector<double>(),
            py::arg("flux_sigma_psf")=-1.0,
            py::arg("psf_delta")=py::none()
        );
    fpfs.def("direct_shapelets", &direct_shapelets,
        "Shapelet basis evaluated at one kernel size and its derivative "
        "along t = sigma^2: (npix, npix / 2 + 1, 2 ncol), the ncol modes "
        "(m00, m20, m22c, m22s, m40, m42c, m42s, m44c, m44s[, m60, m64c, "
        "m64s]) then their derivatives.  kmax is in 1 / pixel.",
        py::arg("npix"),
        py::arg("ncol"),
        py::arg("scale"),
        py::arg("sigma"),
        py::arg("kmax")
    );
    // n_mask_base sentinel for PSF-invalid sources (always skipped).
    fpfs.attr("PSF_INVALID_MASK_VALUE") =
        psfmodel::psf_invalid_mask_value;
}

    } // namespace fpfs
}
