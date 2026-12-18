/** Build/evaluate the GBSA TorchScript module using an existing LibTorch.
 *
 * This executable is called once during simulation setup to save a module;
 * mlforce_ft loads it and computes the dynamics forces through its own LibTorch.
 * The `evaluate` operation is ONLY for validation, never an MD force callback.
 * Both commands use CPU tensors, matching the audited E2E plugin tensor device.
 * OBC2/ACE formulas live in gbsa_methods.ts, with provenance in ../model.py.
 */
#include <torch/script.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/version.h>
#include <ATen/Parallel.h>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
// Must match backend.MODEL_KEYS. All are doubles; n_ghosts is a separate int.
const std::vector<std::string> keys = {
    "alpha", "solute_dielectric", "solvent_dielectric", "radius_sigma_scale",
    "radius_offset_nm", "obc_offset_nm", "screening_scale",
    "surface_coefficient_kj_mol_nm2", "probe_radius_nm",
    "distance_softening_nm", "kappa_nm_inv"};

/// Read a finite numeric field; reject malformed or truncated protocol files.
double number(std::istream& in) {
    double x;
    if (!(in >> x) || !std::isfinite(x))
        throw std::runtime_error("Missing or nonfinite numeric input");
    return x;
}

/// Compile methods into a module with typed attributes and float64 buffers.
torch::jit::Module build(const std::string& source_path,
                         const std::string& settings_path) {
    std::ifstream settings(settings_path);
    std::string magic;
    settings >> magic;
    if (magic != "FT_GBSA_V1" && magic != "FT_GBSA_V2") throw std::runtime_error("Invalid settings protocol");
    double count = number(settings);
    if (count < 1 || count != std::floor(count) || count > 100000)
        throw std::runtime_error("Invalid ghost count");
    const auto n = static_cast<int64_t>(count);
    std::vector<double> box(3);
    for (double& v : box) {
        v = number(settings);
        if (v <= 0) throw std::runtime_error("Box lengths must be positive");
    }
    torch::jit::Module module("GhostGBSAReference");
    module.register_attribute("n_ghosts", c10::IntType::get(), n);
    for (const auto& name : keys)
        module.register_attribute(name, c10::FloatType::get(), number(settings));
    auto flag = [&](const char* name) {
        double x = number(settings);
        if (x != 0.0 && x != 1.0) throw std::runtime_error(std::string("Invalid Boolean: ") + name);
        return x == 1.0;
    };
    const bool fixed = magic == "FT_GBSA_V2" && flag("fixed_radius_mode");
    const double fixed_radius = magic == "FT_GBSA_V2" ? number(settings) : 0.170;
    const bool engulf = magic == "FT_GBSA_V2" && flag("full_engulfment");
    module.register_attribute("fixed_radius_mode", c10::BoolType::get(), fixed);
    module.register_attribute("fixed_radius_nm", c10::FloatType::get(), fixed_radius);
    module.register_attribute("full_engulfment", c10::BoolType::get(), engulf);
    std::string extra;
    if (settings >> extra) throw std::runtime_error("Unexpected extra settings");
    auto value = [&](const char* name) { return module.attr(name).toDouble(); };
    if (value("alpha") < 0 || value("solute_dielectric") <= 0 ||
        value("solvent_dielectric") <= 0 || value("radius_sigma_scale") <= 0 ||
        value("obc_offset_nm") <= 0 || value("screening_scale") <= 0 ||
        value("screening_scale") > 1 || value("surface_coefficient_kj_mol_nm2") < 0 ||
        value("probe_radius_nm") < 0 || value("distance_softening_nm") <= 0 ||
        value("kappa_nm_inv") < 0 || (fixed && fixed_radius <= value("obc_offset_nm")))
        throw std::runtime_error("Model parameter outside its allowed domain");
    module.register_attribute("coulomb_kj_mol_nm", c10::FloatType::get(), 138.935485);
    module.register_buffer("box_nm", torch::tensor(box, torch::kFloat64));
    module.register_buffer("off_diagonal", 1.0 - torch::eye(n, torch::kFloat64));
    std::ifstream source(source_path);
    if (!source) throw std::runtime_error("Cannot read TorchScript methods");
    std::stringstream text;
    text << source.rdbuf();
    module.define(text.str());
    module.eval();
    return module;
}

/// Write flat numerical arrays to JSON for NumPy validation, without a JSON lib.
void array(std::ostream& out, const torch::Tensor& tensor) {
    auto flat = tensor.detach().to(torch::kCPU).to(torch::kFloat64).contiguous().view({-1});
    out << '[';
    const double* data = flat.data_ptr<double>();
    for (int64_t i=0; i<flat.numel(); ++i) {
        if (!std::isfinite(data[i])) throw std::runtime_error("Nonfinite model output");
        if (i) out << ',';
        out << data[i];
    }
    out << ']';
}

/// Evaluate the saved module's scalar and true, unweighted autograd derivatives.
void evaluate(const std::string& model_path, const std::string& input_path,
              const std::string& output_path) {
    auto module = torch::jit::load(model_path, torch::kCPU);
    module.eval();
    const int64_t n = module.attr("n_ghosts").toInt();
    std::ifstream input(input_path);
    std::string magic;
    input >> magic;
    if (magic != "FT_GBSA_FRAME_V1" || number(input) != n)
        throw std::runtime_error("Invalid frame protocol or ghost count");
    std::vector<float> xyz(n*3), signals(n*3);
    for (int64_t i=0; i<n; ++i) {
        for (int j=0; j<3; ++j) xyz[3*i+j] = static_cast<float>(number(input));
        for (int j=0; j<3; ++j) signals[3*i+j] = static_cast<float>(number(input));
    }
    std::string extra;
    if (input >> extra) throw std::runtime_error("Unexpected extra frame fields");
    auto x = torch::from_blob(xyz.data(), {n,3}, torch::kFloat32).clone().set_requires_grad(true);
    auto s = torch::from_blob(signals.data(), {n,3}, torch::kFloat32).clone().set_requires_grad(true);
    auto batch = torch::zeros({n}, torch::kInt64);
    auto tim = torch::zeros({1}, torch::kFloat32);
    auto energy = module.get_method("forward_scale")({x, s, batch, tim}).toTensor();
    auto grads = torch::autograd::grad({energy}, {x,s});
    double e = energy.item<double>();
    if (!std::isfinite(e)) throw std::runtime_error("Nonfinite model energy");
    std::ofstream output(output_path);
    if (!output) throw std::runtime_error("Cannot write evaluation output");
    output << std::setprecision(17) << "{\"energy_kj_mol\":" << e
           << ",\"forces_kj_mol_nm\":";
    array(output, -10.0*grads[0]);
    output << ",\"derivatives\":";
    array(output, grads[1]);
    output << "}\n";
    if (!output) throw std::runtime_error("Failed writing evaluation output");
}
} // namespace

/// Commands: info | export METHODS SETTINGS OUTPUT.pt | evaluate MODEL FRAME OUT.
int main(int argc, char** argv) {
    try {
        at::set_num_threads(1);
        if (argc==2 && std::string(argv[1])=="info") {
            std::cout << "{\"libtorch_version\":\"" << TORCH_VERSION << "\",\"cxx11_abi\":"
#ifdef _GLIBCXX_USE_CXX11_ABI
                      << _GLIBCXX_USE_CXX11_ABI
#else
                      << "null"
#endif
                      << ",\"settings_protocol\":2,\"tensor_device\":\"cpu\"}\n";
        } else if (argc==5 && std::string(argv[1])=="export") {
            auto module = build(argv[2], argv[3]);
            module.save(argv[4]);
        } else if (argc==5 && std::string(argv[1])=="evaluate") {
            evaluate(argv[2],argv[3],argv[4]);
        } else {
            throw std::runtime_error("Usage: ft_gbsa_libtorch info | export METHODS SETTINGS OUT.pt | evaluate MODEL FRAME OUT.json");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ft_gbsa_libtorch: " << error.what() << '\n';
        return 1;
    }
}
