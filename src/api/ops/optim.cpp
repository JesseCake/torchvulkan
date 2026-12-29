#include <torch/extension.h>
#include <cmath>
#include <cstring>
#include <map>
#include <optional>
#include <vector>
#include "api/ops/helpers.h"
#include "api/ops/internal.h"

namespace {

enum class AdamMode
{
    ORIGINAL, 
    ADAMW
};

// nullopt when the gradient scaler skips this step
std::optional<std::vector<double>> read_steps(const at::Device& device, const c10::optional<at::Tensor>& found_inf, at::TensorList steps)
{
    bool scaled = found_inf.has_value() && found_inf->defined();
    std::vector<at::Tensor> parts;
    if (scaled) parts.push_back(found_inf->reshape({1}).to(device, at::kFloat));
    for (const at::Tensor& step : steps) parts.push_back(step.reshape({1}).to(device, at::kFloat));
    if (parts.empty()) return std::vector<double>();

    at::Tensor host = at::cat(parts).cpu();
    const float* data = host.const_data_ptr<float>();
    if (scaled && data[0] == 1.0f) return std::nullopt;
    return std::vector<double>(data + (scaled ? 1 : 0), data + host.numel());
}

at::Tensor prepare_grad(const at::Tensor& grad, at::ScalarType compute, const c10::optional<at::Tensor>& grad_scale, bool maximize)
{
    at::Tensor g = grad.to(compute);
    if (grad_scale.has_value() && grad_scale->defined()) {
        g = at::div(g, grad_scale->reshape({}).to(compute));
        grad.copy_(g);
    }
    return maximize ? at::neg(g) : g;
}

void adam_step(
    const at::Tensor& param,
    const at::Tensor& grad,
    const at::Tensor& exp_avg,
    const at::Tensor& exp_avg_sq,
    const at::Tensor& max_exp_avg_sq,
    double step,
    double lr,
    double beta1,
    double beta2,
    double weight_decay,
    double eps,
    bool amsgrad,
    bool maximize,
    const c10::optional<at::Tensor>& grad_scale,
    AdamMode mode)
{
    at::ScalarType compute = reduce_accumulate_dtype(param.scalar_type());
    at::Tensor g = prepare_grad(grad, compute, grad_scale, maximize);
    at::Tensor p = param.to(compute);
    if (weight_decay != 0.0) {
        if (mode == AdamMode::ORIGINAL) g = at::add(g, p, weight_decay);
        else p = at::mul(p, 1.0 - lr * weight_decay);
    }

    at::Tensor m = at::lerp(exp_avg.to(compute), g, 1.0 - beta1);
    at::Tensor v = at::add(at::mul(exp_avg_sq.to(compute), beta2), at::mul(at::mul(g, 1.0 - beta2), g));
    exp_avg.copy_(m);
    exp_avg_sq.copy_(v);

    at::Tensor second = v;
    if (amsgrad) {
        second = at::maximum(max_exp_avg_sq.to(compute), v);
        max_exp_avg_sq.copy_(second);
    }

    const double bias_correction1 = 1.0 - std::pow(beta1, step);
    const double bias_correction2_sqrt = std::sqrt(1.0 - std::pow(beta2, step));
    at::Tensor denom = at::add(at::div(at::sqrt(second), bias_correction2_sqrt), eps);
    param.copy_(at::sub(p, at::div(at::mul(m, lr / bias_correction1), denom)));
}

// multi_tensor.slang: one workgroup per chunk of MULTI_TENSOR_CHUNK elements of one tensor of a list
constexpr uint32_t MULTI_TENSOR_WG = 256;
constexpr uint64_t MULTI_TENSOR_CHUNK = MULTI_TENSOR_WG * 16; // ITEMS in multi_tensor.slang

// the table of a list's tensors (addresses and element counts, as the kernel's stride says) and its chunk list
struct MultiTensorTable {
    std::vector<uint64_t> entries;
    std::vector<uint32_t> chunks;
    uint32_t tensors = 0;

    void add(std::initializer_list<uint64_t> entry, uint64_t numel)
    {
        entries.insert(entries.end(), entry.begin(), entry.end());
        for (uint64_t first = 0; first < numel; first += MULTI_TENSOR_CHUNK) {
            chunks.push_back(tensors);
            chunks.push_back(static_cast<uint32_t>(first));
        }
        tensors++;
    }
    uint32_t num_chunks() const { return static_cast<uint32_t>(chunks.size() / 2); }
};

// a host array as a device tensor: copied into a staging buffer before this returns
at::Tensor upload_words(const void* data, size_t bytes, const at::Device& device)
{
    at::Tensor host = at::empty({static_cast<int64_t>((bytes + 7) / 8)}, at::TensorOptions().dtype(at::kLong));
    std::memcpy(host.data_ptr(), data, bytes);
    return host.to(device);
}

// contiguous, on the list's device, of a dtype the kernel takes, and indexable by the kernel's 32-bit chunk starts
bool multi_tensor_ok(const at::Tensor& t, const at::Device& device, at::ScalarType dtype)
{
    return t.defined() && t.device() == device && t.scalar_type() == dtype && t.is_contiguous() && t.numel() < (int64_t(1) << 32);
}

// an optional float scalar the kernel reads on the device
bool device_scalar(const c10::optional<at::Tensor>& t, const at::Device& device)
{
    return !t.has_value() || !t->defined() || (t->device() == device && t->scalar_type() == at::kFloat && t->numel() == 1 && t->is_contiguous());
}

// the whole list in multi_tensor_adam_main, one dispatch per dtype; false (and nothing done) where it can't take all of it
bool fused_adam_multi_tensor(
    at::TensorList params, at::TensorList grads, at::TensorList exp_avgs, at::TensorList exp_avg_sqs,
    at::TensorList max_exp_avg_sqs, at::TensorList state_steps, double lr, const at::Tensor* lr_tensor, double beta1,
    double beta2, double weight_decay, double eps, bool amsgrad, bool maximize,
    const c10::optional<at::Tensor>& grad_scale, const c10::optional<at::Tensor>& found_inf, AdamMode mode)
{
    const at::Device device_id = params[0].device();
    if (device_id.type() != c10::DeviceType::PrivateUse1) return false;
    DeviceContext* device = get_device_context(params[0]);
    // the bias corrections are float64 products (powSteps); without shaderFloat64 the host computes them instead
    if (!device->support_float64) return false;
    if (!device_scalar(grad_scale, device_id) || !device_scalar(found_inf, device_id)) return false;
    if (lr_tensor && !device_scalar(*lr_tensor, device_id)) return false;

    std::map<at::ScalarType, std::vector<size_t>> groups;
    for (size_t i = 0; i < params.size(); i++) {
        at::ScalarType dtype = params[i].scalar_type();
        int64_t numel = params[i].numel();
        bool ok = can_dispatch(device, torchvulkan::Kernel::MULTI_TENSOR_ADAM, dtype) &&
            multi_tensor_ok(params[i], device_id, dtype) && multi_tensor_ok(grads[i], device_id, dtype) &&
            multi_tensor_ok(exp_avgs[i], device_id, dtype) && multi_tensor_ok(exp_avg_sqs[i], device_id, dtype) &&
            (!amsgrad || multi_tensor_ok(max_exp_avg_sqs[i], device_id, dtype)) &&
            grads[i].numel() == numel && exp_avgs[i].numel() == numel && exp_avg_sqs[i].numel() == numel &&
            (!amsgrad || max_exp_avg_sqs[i].numel() == numel) &&
            state_steps[i].device() == device_id && state_steps[i].scalar_type() == at::kFloat && state_steps[i].numel() == 1;
        if (!ok) return false;
        if (numel > 0) groups[dtype].push_back(i);
    }

    bool has_scale = grad_scale.has_value() && grad_scale->defined();
    bool has_inf = found_inf.has_value() && found_inf->defined();
    uint64_t beta1_bits, beta2_bits;
    std::memcpy(&beta1_bits, &beta1, 8);
    std::memcpy(&beta2_bits, &beta2, 8);
    for (auto& [dtype, indices] : groups) {
        Bindings io;
        MultiTensorTable table;
        for (size_t i : indices) {
            uint64_t numel = static_cast<uint64_t>(params[i].numel());
            // the step is read through a pointer in the table: io.read orders it after the _foreach_add_ before this op
            table.add({io.write(params[i]), has_scale ? io.write(grads[i]) : io.read(grads[i]), io.write(exp_avgs[i]), io.write(exp_avg_sqs[i]),
                       amsgrad ? io.write(max_exp_avg_sqs[i]) : 0, io.read(state_steps[i]), numel, 0},
                numel);
        }
        at::Tensor entries = upload_words(table.entries.data(), table.entries.size() * 8, device_id);
        at::Tensor chunks = upload_words(table.chunks.data(), table.chunks.size() * 4, device_id);
        kernels::MultiTensorAdam::Spec spec{
            .WG_x = MULTI_TENSOR_WG,
            .ADAMW = static_cast<uint32_t>(mode == AdamMode::ADAMW),
            .AMSGRAD = static_cast<uint32_t>(amsgrad),
            .MAXIMIZE = static_cast<uint32_t>(maximize),
            .HAS_GRAD_SCALE = static_cast<uint32_t>(has_scale),
            .HAS_FOUND_INF = static_cast<uint32_t>(has_inf),
            .LR_TENSOR = static_cast<uint32_t>(lr_tensor != nullptr),
        };
        kernels::MultiTensorAdam::Push push{
            .table = io.read(entries),
            .chunks = io.read(chunks),
            .scale = has_scale ? io.read(*grad_scale) : 0,
            .found_inf = has_inf ? io.read(*found_inf) : 0,
            .lr_tensor = lr_tensor ? io.read(*lr_tensor) : 0,
            .beta1 = beta1_bits,
            .beta2 = beta2_bits,
            .lr = static_cast<float>(lr),
            .weight_decay = static_cast<float>(weight_decay),
            .eps = static_cast<float>(eps),
            .num_chunks = table.num_chunks(),
        };
        dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::MULTI_TENSOR_ADAM, dtype}, device->default_subgroup_size, spec, push, io,
            table.num_chunks());
    }
    return true;
}

void fused_adam(
    at::TensorList params,
    at::TensorList grads,
    at::TensorList exp_avgs,
    at::TensorList exp_avg_sqs,
    at::TensorList max_exp_avg_sqs,
    at::TensorList state_steps,
    double lr,
    double beta1,
    double beta2,
    double weight_decay,
    double eps,
    bool amsgrad,
    bool maximize,
    const c10::optional<at::Tensor>& grad_scale,
    const c10::optional<at::Tensor>& found_inf,
    AdamMode mode,
    const at::Tensor* lr_tensor = nullptr)
{
    const size_t n = params.size();
    TORCH_CHECK(grads.size() == n);
    TORCH_CHECK(exp_avgs.size() == n);
    TORCH_CHECK(exp_avg_sqs.size() == n);
    TORCH_CHECK(amsgrad ? max_exp_avg_sqs.size() == n : max_exp_avg_sqs.empty());
    TORCH_CHECK(state_steps.size() == n);
    if (n == 0) return;

    // on the GPU: the steps, found_inf and a tensor lr are read there, so nothing waits for the backward pass to finish
    if (fused_adam_multi_tensor(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, lr, lr_tensor, beta1, beta2,
            weight_decay, eps, amsgrad, maximize, grad_scale, found_inf, mode)) return;
    if (lr_tensor) lr = lr_tensor->item<double>();

    std::optional<std::vector<double>> steps = read_steps(params[0].device(), found_inf, state_steps);
    if (!steps) return;

    for (size_t i = 0; i < n; ++i) {
        adam_step(params[i], grads[i], exp_avgs[i], exp_avg_sqs[i], amsgrad ? max_exp_avg_sqs[i] : at::Tensor(), (*steps)[i], lr, beta1, beta2, weight_decay,
            eps, amsgrad, maximize, grad_scale, mode);
    }
}

void fused_adam_vulkan_(
    at::TensorList params, at::TensorList grads, at::TensorList exp_avgs, at::TensorList exp_avg_sqs,
    at::TensorList max_exp_avg_sqs, at::TensorList state_steps, double lr, double beta1, double beta2,
    double weight_decay, double eps, bool amsgrad, bool maximize,
    const c10::optional<at::Tensor>& grad_scale, const c10::optional<at::Tensor>& found_inf)
{
    fused_adam(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, lr, beta1, beta2,
        weight_decay, eps, amsgrad, maximize, grad_scale, found_inf, AdamMode::ORIGINAL
    );
}

void fused_adam_tensor_lr_vulkan_(
    at::TensorList params, at::TensorList grads, at::TensorList exp_avgs, at::TensorList exp_avg_sqs,
    at::TensorList max_exp_avg_sqs, at::TensorList state_steps, const at::Tensor& lr, double beta1, double beta2,
    double weight_decay, double eps, bool amsgrad, bool maximize,
    const c10::optional<at::Tensor>& grad_scale, const c10::optional<at::Tensor>& found_inf)
{
    fused_adam(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, 0.0, beta1, beta2,
        weight_decay, eps, amsgrad, maximize, grad_scale, found_inf, AdamMode::ORIGINAL, &lr
    );
}

void fused_adamw_vulkan_(
    at::TensorList params, at::TensorList grads, at::TensorList exp_avgs, at::TensorList exp_avg_sqs,
    at::TensorList max_exp_avg_sqs, at::TensorList state_steps, double lr, double beta1, double beta2,
    double weight_decay, double eps, bool amsgrad, bool maximize,
    const c10::optional<at::Tensor>& grad_scale, const c10::optional<at::Tensor>& found_inf)
{
    fused_adam(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, lr, beta1, beta2,
        weight_decay, eps, amsgrad, maximize, grad_scale, found_inf, AdamMode::ADAMW
    );
}

void fused_adamw_tensor_lr_vulkan_(
    at::TensorList params, at::TensorList grads, at::TensorList exp_avgs, at::TensorList exp_avg_sqs,
    at::TensorList max_exp_avg_sqs, at::TensorList state_steps, const at::Tensor& lr, double beta1, double beta2,
    double weight_decay, double eps, bool amsgrad, bool maximize,
    const c10::optional<at::Tensor>& grad_scale, const c10::optional<at::Tensor>& found_inf)
{
    fused_adam(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, 0.0, beta1, beta2,
        weight_decay, eps, amsgrad, maximize, grad_scale, found_inf, AdamMode::ADAMW, &lr
    );
}

void fused_sgd_vulkan_(
    at::TensorList params,
    at::TensorList grads,
    at::TensorList momentum_buffer_list,
    double weight_decay,
    double momentum,
    double lr,
    double dampening,
    bool nesterov,
    bool maximize,
    bool is_first_step,
    const c10::optional<at::Tensor>& grad_scale,
    const c10::optional<at::Tensor>& found_inf)
{
    const size_t n = params.size();
    TORCH_CHECK(grads.size() == n);
    const bool has_momentum = momentum != 0.0;
    TORCH_CHECK(has_momentum ? momentum_buffer_list.size() == n : momentum_buffer_list.empty());
    if (n == 0) return;

    if (!read_steps(params[0].device(), found_inf, {})) return;

    for (size_t i = 0; i < n; ++i) {
        at::ScalarType compute = reduce_accumulate_dtype(params[i].scalar_type());
        at::Tensor g = prepare_grad(grads[i], compute, grad_scale, maximize);
        at::Tensor p = params[i].to(compute);
        if (weight_decay != 0.0) g = at::add(g, p, weight_decay);
        if (has_momentum) {
            at::Tensor buf = is_first_step ? g : at::add(at::mul(momentum_buffer_list[i].to(compute), momentum), at::mul(g, 1.0 - dampening));
            momentum_buffer_list[i].copy_(buf);
            g = nesterov ? at::add(g, buf, momentum) : buf;
        }
        params[i].copy_(at::sub(p, at::mul(g, lr)));
    }
}

void fused_sgd_tensor_lr_vulkan_(
    at::TensorList params, at::TensorList grads, at::TensorList momentum_buffer_list, double weight_decay,
    double momentum, const at::Tensor& lr, double dampening, bool nesterov, bool maximize, bool is_first_step,
    const c10::optional<at::Tensor>& grad_scale, const c10::optional<at::Tensor>& found_inf)
{
    fused_sgd_vulkan_(params, grads, momentum_buffer_list, weight_decay, momentum, lr.item<double>(), dampening,
        nesterov, maximize, is_first_step, grad_scale, found_inf
    );
}

void fused_adagrad_vulkan_(
    at::TensorList params,
    at::TensorList grads,
    at::TensorList state_sums,
    at::TensorList state_steps,
    double lr,
    double lr_decay,
    double weight_decay,
    double eps,
    bool maximize,
    const c10::optional<at::Tensor>& grad_scale,
    const c10::optional<at::Tensor>& found_inf)
{
    const size_t n = params.size();
    TORCH_CHECK(grads.size() == n);
    TORCH_CHECK(state_sums.size() == n);
    TORCH_CHECK(state_steps.size() == n);
    if (n == 0) return;

    std::optional<std::vector<double>> steps = read_steps(params[0].device(), found_inf, state_steps);
    if (!steps) return;

    for (size_t i = 0; i < n; ++i) {
        at::ScalarType compute = reduce_accumulate_dtype(params[i].scalar_type());
        at::Tensor g = prepare_grad(grads[i], compute, grad_scale, maximize);
        at::Tensor p = params[i].to(compute);
        if (weight_decay != 0.0) g = at::add(g, p, weight_decay);
        at::Tensor sum = at::add(state_sums[i].to(compute), at::mul(g, g));
        state_sums[i].copy_(sum);
        double clr = lr / (1.0 + ((*steps)[i] - 1.0) * lr_decay);
        params[i].copy_(at::sub(p, at::div(at::mul(g, clr), at::add(at::sqrt(sum), eps))));
    }
}

void fused_adagrad_tensor_lr_vulkan_(
    at::TensorList params, at::TensorList grads, at::TensorList state_sums, at::TensorList state_steps,
    const at::Tensor& lr, double lr_decay, double weight_decay, double eps, bool maximize,
    const c10::optional<at::Tensor>& grad_scale, const c10::optional<at::Tensor>& found_inf)
{
    fused_adagrad_vulkan_(params, grads, state_sums, state_steps, lr.item<double>(), lr_decay, weight_decay, eps,
        maximize, grad_scale, found_inf
    );
}

// grads *= inv_scale, and found_inf = 1 if any grad held inf or nan: one dispatch per dtype for the contiguous grads
void amp_foreach_non_finite_check_and_unscale_vulkan_(at::TensorList self, at::Tensor& found_inf, const at::Tensor& inv_scale)
{
    TORCH_CHECK(inv_scale.numel() == 1, "inv_scale must be a 1-element tensor.");
    TORCH_CHECK(found_inf.numel() == 1, "found_inf must be a 1-element tensor.");
    TORCH_CHECK(inv_scale.scalar_type() == at::kFloat, "inv_scale must be a float tensor.");
    TORCH_CHECK(found_inf.scalar_type() == at::kFloat, "found_inf must be a float tensor.");

    const at::Device device_id = found_inf.device();
    bool fast = device_id.type() == c10::DeviceType::PrivateUse1 && found_inf.is_contiguous() && inv_scale.device() == device_id &&
        get_device_context(found_inf)->support_subgroup_shuffle_vote;
    DeviceContext* device = fast ? get_device_context(found_inf) : nullptr;
    std::map<at::ScalarType, std::vector<size_t>> groups;
    std::vector<size_t> rest;
    for (size_t i = 0; i < self.size(); i++) {
        const at::Tensor& t = self[i];
        if (t.numel() == 0) continue;
        if (fast && can_dispatch(device, torchvulkan::Kernel::MULTI_TENSOR_UNSCALE, t.scalar_type()) && multi_tensor_ok(t, device_id, t.scalar_type()))
            groups[t.scalar_type()].push_back(i);
        else rest.push_back(i);
    }

    for (auto& [dtype, indices] : groups) {
        Bindings io;
        MultiTensorTable table;
        for (size_t i : indices) {
            uint64_t numel = static_cast<uint64_t>(self[i].numel());
            table.add({io.write(self[i]), numel}, numel);
        }
        at::Tensor entries = upload_words(table.entries.data(), table.entries.size() * 8, device_id);
        at::Tensor chunks = upload_words(table.chunks.data(), table.chunks.size() * 4, device_id);
        kernels::MultiTensorUnscale::Spec spec{.WG_x = MULTI_TENSOR_WG};
        kernels::MultiTensorUnscale::Push push{
            .table = io.read(entries),
            .chunks = io.read(chunks),
            .scale = io.read(inv_scale),
            .found_inf = io.write(found_inf),
            .lr_tensor = 0, // the adam kernel's push constants, unused here
            .beta1 = 0,
            .beta2 = 0,
            .lr = 0.0f,
            .weight_decay = 0.0f,
            .eps = 0.0f,
            .num_chunks = table.num_chunks(),
        };
        dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::MULTI_TENSOR_UNSCALE, dtype}, device->default_subgroup_size, spec, push, io,
            table.num_chunks());
    }

    // the rest one by one, as before
    for (size_t i : rest) {
        const at::Tensor& t = self[i];
        at::Tensor nonfinite = at::logical_not(at::all(at::isfinite(t))).to(at::kFloat);
        found_inf.copy_(at::maximum(found_inf, nonfinite.reshape(found_inf.sizes())));
        t.mul_(inv_scale);
    }
}

} // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("_amp_foreach_non_finite_check_and_unscale_", &amp_foreach_non_finite_check_and_unscale_vulkan_);
    m.impl("_fused_adam_", &fused_adam_vulkan_);
    m.impl("_fused_adam_.tensor_lr", &fused_adam_tensor_lr_vulkan_);
    m.impl("_fused_adamw_", &fused_adamw_vulkan_);
    m.impl("_fused_adamw_.tensor_lr", &fused_adamw_tensor_lr_vulkan_);
    m.impl("_fused_sgd_", &fused_sgd_vulkan_);
    m.impl("_fused_sgd_.tensor_lr", &fused_sgd_tensor_lr_vulkan_);
    m.impl("_fused_adagrad_", &fused_adagrad_vulkan_);
    m.impl("_fused_adagrad_.tensor_lr", &fused_adagrad_tensor_lr_vulkan_);
}
