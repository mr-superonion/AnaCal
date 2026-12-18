#include "anacal.h"

namespace anacal {
namespace detector {
void
pyExportDetector(py::module_& m) {
    py::module_ detector = m.def_submodule(
        "detector", "submodule for detector"
    );
    detector.def("find_peaks", &find_peaks,
        "Find peaks in a cell.\n\n"
        "img_array, psf_array and noise_array are either single images or "
        "(nband, ...) stacks; with a stack, variance takes one value per band "
        "and the bands are averaged with inverse-variance weights after each "
        "band's PSF has been removed.  Pass weights to pin that averaging to "
        "a specific set instead of deriving it.  "
        "The PSF stamp must be centred on pixel (npsf // 2, npsf // 2), "
        "0-based: that pixel is shifted to the FFT origin, so a PSF centred "
        "elsewhere shifts the detection image and every detected position.",
        py::arg("img_array"),
        py::arg("psf_array"),
        py::arg("sigma_arcsec"),
        py::arg("snr_min"),
        py::arg("variance"),
        py::arg("omega_f"),
        py::arg("omega_v"),
        py::arg("cell"),
        py::arg("noise_array")=py::none(),
        py::arg("image_bound")=0,
        py::arg("weights")=py::none(),
        py::arg("multiband_coadd_variance")=py::none()
    );
    detector.def("band_weights",
        static_cast<std::vector<double>(*)(
            double, double, const py::array_t<double>&,
            const std::vector<double>&)>(&band_weights),
        "Normalised inverse-variance weights per band at a smoothing scale",
        py::arg("scale"),
        py::arg("sigma_arcsec"),
        py::arg("psf_array"),
        py::arg("variance")
    );
    detector.def("coadd_smoothed_variance",
        static_cast<double(*)(
            double, double, const py::array_t<double>&,
            const std::vector<double>&, const std::vector<double>&, int)>(
                &coadd_smoothed_variance),
        "Variance of the band-averaged smoothed image for fixed weights; "
        "with size_power = 0, 1, 2 instead Var(m0), Cov(m0, D), Var(D) of "
        "the moments of the FPFS size ratio measured on that image, "
        "D = 2 m0 - m2",
        py::arg("scale"),
        py::arg("sigma_arcsec"),
        py::arg("psf_array"),
        py::arg("variance"),
        py::arg("weights"),
        py::arg("size_power") = -1
    );
}

} // end of detector
} // end of anacal
