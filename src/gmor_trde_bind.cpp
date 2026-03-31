#include <stdexcept>
#include <tuple>
#include <vector>

#include <Eigen/Core>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "gmor.h"
#include "trde.h"

namespace py = pybind11;

namespace {

using Corr = std::tuple<int, int, float>;

void validate_xyz(const py::array_t<float, py::array::c_style | py::array::forcecast>& xyz,
                  const char* name) {
    if (xyz.ndim() != 2 || xyz.shape(1) != 3) {
        throw std::invalid_argument(std::string(name) + " must be a (K, 3) float array");
    }
}

void arrays_to_correspondences(const py::array_t<float, py::array::c_style | py::array::forcecast>& src_xyz,
                               const py::array_t<float, py::array::c_style | py::array::forcecast>& tgt_xyz,
                               Eigen::Matrix3Xf& src,
                               Eigen::Matrix3Xf& tgt,
                               std::vector<Corr>& corrs) {
    validate_xyz(src_xyz, "src_xyz");
    validate_xyz(tgt_xyz, "tgt_xyz");
    if (src_xyz.shape(0) != tgt_xyz.shape(0)) {
        throw std::invalid_argument("src_xyz and tgt_xyz must have the same K");
    }

    const auto src_in = src_xyz.unchecked<2>();
    const auto tgt_in = tgt_xyz.unchecked<2>();
    const ssize_t k = src_xyz.shape(0);

    src.resize(3, k);
    tgt.resize(3, k);
    corrs.clear();
    corrs.reserve(static_cast<size_t>(k));

    for (ssize_t i = 0; i < k; ++i) {
        src(0, i) = src_in(i, 0);
        src(1, i) = src_in(i, 1);
        src(2, i) = src_in(i, 2);

        tgt(0, i) = tgt_in(i, 0);
        tgt(1, i) = tgt_in(i, 1);
        tgt(2, i) = tgt_in(i, 2);

        corrs.emplace_back(static_cast<int>(i), static_cast<int>(i), 1.0f);
    }
}

py::array_t<double> eigen4f_to_numpy(const Eigen::Matrix4f& T) {
    py::array_t<double> out({4, 4});
    auto out_u = out.mutable_unchecked<2>();
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            out_u(r, c) = static_cast<double>(T(r, c));
        }
    }
    return out;
}

py::array_t<double> gmor_solve(
    py::array_t<float, py::array::c_style | py::array::forcecast> src_xyz,
    py::array_t<float, py::array::c_style | py::array::forcecast> tgt_xyz,
    float noise_bound,
    int top_k = 12,
    float rho = 0.25f,
    bool rot_near_z = false,
    int num_threads = 12,
    float branch_eps = 5e-2f,
    float bound_eps = 1e-3f,
    bool normalize = false) {
    Eigen::Matrix3Xf src;
    Eigen::Matrix3Xf tgt;
    std::vector<Corr> corrs;
    arrays_to_correspondences(src_xyz, tgt_xyz, src, tgt, corrs);

    gmor::GMOSolver solver;
    solver.setTopk(top_k);
    solver.setRho(rho);
    solver.setRotNearZ(rot_near_z);
    solver.setNoiseBound(noise_bound);
    solver.setNumThreads(num_threads);
    solver.setBranchThreshold(branch_eps);
    solver.setBoundThreshold(bound_eps);
    solver.setNormalize(normalize);

    return eigen4f_to_numpy(solver.solve(src, tgt, corrs));
}

py::array_t<double> trde_solve(
    py::array_t<float, py::array::c_style | py::array::forcecast> src_xyz,
    py::array_t<float, py::array::c_style | py::array::forcecast> tgt_xyz,
    float noise_bound,
    int num_threads = 12,
    float branch_eps = 5e-2f,
    float bound_eps = 1e-3f,
    bool normalize = true) {
    Eigen::Matrix3Xf src;
    Eigen::Matrix3Xf tgt;
    std::vector<Corr> corrs;
    arrays_to_correspondences(src_xyz, tgt_xyz, src, tgt, corrs);

    trde::TRDESolver solver;
    solver.setNoiseBound(noise_bound);
    solver.setNumThreads(num_threads);
    solver.setBranchThreshold(branch_eps);
    solver.setBoundThreshold(bound_eps);
    solver.setNormalize(normalize);

    return eigen4f_to_numpy(solver.solve(src, tgt, corrs));
}

} // namespace

PYBIND11_MODULE(gmor_trde_solver, m) {
    m.doc() = "GMOR/TRDE pybind interface";

    m.def(
        "gmor_solve",
        &gmor_solve,
        py::arg("src_xyz"),
        py::arg("tgt_xyz"),
        py::arg("noise_bound"),
        py::arg("top_k") = 12,
        py::arg("rho") = 0.25f,
        py::arg("rot_near_z") = false,
        py::arg("num_threads") = 12,
        py::arg("branch_eps") = 5e-2f,
        py::arg("bound_eps") = 1e-3f,
        py::arg("normalize") = false,
        R"doc(
Run GMOR on precomputed correspondences.

Args:
    src_xyz: (K, 3) float32 numpy array (source correspondence points)
    tgt_xyz: (K, 3) float32 numpy array (target correspondence points)
    noise_bound: inlier threshold in meters

Returns:
    (4, 4) float64 rigid transform matrix.
)doc");

    m.def(
        "trde_solve",
        &trde_solve,
        py::arg("src_xyz"),
        py::arg("tgt_xyz"),
        py::arg("noise_bound"),
        py::arg("num_threads") = 12,
        py::arg("branch_eps") = 5e-2f,
        py::arg("bound_eps") = 1e-3f,
        py::arg("normalize") = true,
        R"doc(
Run TRDE on precomputed correspondences.

Args:
    src_xyz: (K, 3) float32 numpy array (source correspondence points)
    tgt_xyz: (K, 3) float32 numpy array (target correspondence points)
    noise_bound: inlier threshold in meters

Returns:
    (4, 4) float64 rigid transform matrix.
)doc");
}
