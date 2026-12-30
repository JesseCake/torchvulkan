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

// _foreach_* ops in multi_tensor_foreach_main: one dispatch for a whole list instead of one (or several) per tensor.
// Op codes match FOREACH_* in multi_tensor.slang.
enum class ForeachOp : uint32_t { MUL = 0, ADD = 1, LERP = 2, ADDCMUL = 3, SQRT = 4, DIV = 5, ADDCDIV = 6, MUL_TENSOR = 7, SUMSQ = 8, NORM = 9 };

struct ForeachArgs {
    at::TensorList x, y, z, out;
    double scalar = 0.0;
    at::ArrayRef<at::Scalar> scalars;   // one per tensor when not empty
    const at::Tensor* scalar_tensor = nullptr;
    at::Tensor* partial = nullptr;      // SUMSQ: filled with a float per chunk
    std::vector<int64_t>* owners = nullptr; // SUMSQ: the tensor of each chunk
};

// false (and nothing done) where the lists aren't one dtype of contiguous tensors on one Vulkan device of equal sizes
bool foreach_multi_tensor(ForeachOp op, const ForeachArgs& a)
{
    if (a.x.empty()) return false;
    const at::Device device_id = a.x[0].device();
    if (device_id.type() != c10::DeviceType::PrivateUse1) return false;
    const at::ScalarType dtype = a.x[0].scalar_type();
    if (!at::isFloatingType(dtype)) return false;
    DeviceContext* device = get_device_context(a.x[0]);
    if (!can_dispatch(device, torchvulkan::Kernel::MULTI_TENSOR_FOREACH, dtype)) return false;
    if (!a.scalars.empty() && a.scalars.size() != a.x.size()) return false;
    if (a.scalar_tensor && !(a.scalar_tensor->device() == device_id && a.scalar_tensor->scalar_type() == at::kFloat &&
                             a.scalar_tensor->numel() == 1 && a.scalar_tensor->is_contiguous())) return false;
    for (at::TensorList list : {a.y, a.z, a.out}) {
        if (!list.empty() && list.size() != a.x.size()) return false;
    }
    for (size_t i = 0; i < a.x.size(); i++) {
        const int64_t numel = a.x[i].numel();
        if (!multi_tensor_ok(a.x[i], device_id, dtype)) return false;
        for (at::TensorList list : {a.y, a.z, a.out}) {
            if (!list.empty() && (!multi_tensor_ok(list[i], device_id, dtype) || list[i].numel() != numel)) return false;
        }
    }

    Bindings io;
    MultiTensorTable table;
    for (size_t i = 0; i < a.x.size(); i++) {
        const uint64_t numel = static_cast<uint64_t>(a.x[i].numel());
        if (op == ForeachOp::SUMSQ && a.owners) {
            for (uint64_t first = 0; first < numel; first += MULTI_TENSOR_CHUNK) a.owners->push_back(static_cast<int64_t>(i));
        }
        if (numel == 0) continue;
        bool in_place = op != ForeachOp::SQRT && op != ForeachOp::SUMSQ;
        float own = a.scalars.empty() ? 0.0f : static_cast<float>(a.scalars[i].toDouble());
        uint32_t own_bits;
        std::memcpy(&own_bits, &own, 4);
        table.add({in_place ? io.write(a.x[i]) : io.read(a.x[i]), a.y.empty() ? 0 : io.read(a.y[i]), a.z.empty() ? 0 : io.read(a.z[i]),
                   a.out.empty() ? 0 : io.write(a.out[i]), numel, own_bits},
            numel);
    }
    if (op == ForeachOp::SUMSQ) *a.partial = at::empty({static_cast<int64_t>(table.num_chunks())}, a.x[0].options().dtype(at::kFloat));
    if (table.num_chunks() == 0) return true;
    at::Tensor entries = upload_words(table.entries.data(), table.entries.size() * 8, device_id);
    at::Tensor chunks = upload_words(table.chunks.data(), table.chunks.size() * 4, device_id);
    kernels::MultiTensorForeach::Spec spec{
        .WG_x = MULTI_TENSOR_WG,
        .FOREACH_OP = static_cast<uint32_t>(op),
        .SCALAR_LIST = static_cast<uint32_t>(!a.scalars.empty()),
    };
    kernels::MultiTensorForeach::Push push{
        .table = io.read(entries),
        .chunks = io.read(chunks),
        .scalar_tensor = a.scalar_tensor ? io.read(*a.scalar_tensor) : 0,
        .partial = op == ForeachOp::SUMSQ ? io.write(*a.partial) : 0,
        .scalar = static_cast<float>(a.scalar),
        .num_chunks = table.num_chunks(),
    };
    dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::MULTI_TENSOR_FOREACH, dtype}, device->default_subgroup_size, spec, push, io,
        table.num_chunks());
    return true;
}

void foreach_mul_scalar_vulkan_(at::TensorList self, const at::Scalar& s)
{
    if (!foreach_multi_tensor(ForeachOp::MUL, {.x = self, .scalar = s.toDouble()})) at::native::foreach_tensor_mul_scalar_kernel_slow_(self, s);
}

void foreach_add_scalar_vulkan_(at::TensorList self, const at::Scalar& s)
{
    if (!foreach_multi_tensor(ForeachOp::ADD, {.x = self, .scalar = s.toDouble()})) at::native::foreach_tensor_add_scalar_kernel_slow_(self, s);
}

void foreach_lerp_scalar_vulkan_(at::TensorList self, at::TensorList end, const at::Scalar& w)
{
    if (!foreach_multi_tensor(ForeachOp::LERP, {.x = self, .y = end, .scalar = w.toDouble()})) at::native::foreach_tensor_lerp_list_kernel_slow_(self, end, w);
}

void foreach_addcmul_scalar_vulkan_(at::TensorList self, at::TensorList t1, at::TensorList t2, const at::Scalar& v)
{
    if (!foreach_multi_tensor(ForeachOp::ADDCMUL, {.x = self, .y = t1, .z = t2, .scalar = v.toDouble()})) {
        at::native::foreach_tensor_addcmul_scalar_slow_(self, t1, t2, v);
    }
}

std::vector<at::Tensor> foreach_sqrt_vulkan(at::TensorList self)
{
    std::vector<at::Tensor> out;
    out.reserve(self.size());
    for (const at::Tensor& t : self) out.push_back(at::empty_like(t, at::MemoryFormat::Contiguous));
    if (foreach_multi_tensor(ForeachOp::SQRT, {.x = self, .out = out})) return out;
    return at::native::foreach_tensor_sqrt_slow(self);
}

void foreach_div_scalarlist_vulkan_(at::TensorList self, at::ArrayRef<at::Scalar> s)
{
    if (!foreach_multi_tensor(ForeachOp::DIV, {.x = self, .scalars = s})) at::native::foreach_tensor_div_scalarlist_kernel_slow_(self, s);
}

void foreach_addcdiv_scalarlist_vulkan_(at::TensorList self, at::TensorList t1, at::TensorList t2, at::ArrayRef<at::Scalar> s)
{
    if (!foreach_multi_tensor(ForeachOp::ADDCDIV, {.x = self, .y = t1, .z = t2, .scalars = s})) {
        at::native::foreach_tensor_addcdiv_scalarlist_slow_(self, t1, t2, s);
    }
}

// the 2-norm of each tensor: chunk sums of squares in one dispatch, then a sum per tensor and a square root
std::vector<at::Tensor> foreach_norm_vulkan(at::TensorList self, const at::Scalar& ord, std::optional<at::ScalarType> dtype)
{
    if (ord.toDouble() == 2.0 && !self.empty()) {
        at::Tensor partial;
        std::vector<int64_t> owners;
        if (foreach_multi_tensor(ForeachOp::SUMSQ, {.x = self, .partial = &partial, .owners = &owners})) {
            const int64_t n = static_cast<int64_t>(self.size());
            at::Tensor norms = at::empty({n}, partial.options());
            // one workgroup per tensor sums its chunks' partials (a tensor's chunks are consecutive)
            DeviceContext* device = get_device_context(norms);
            Bindings io;
            MultiTensorTable table;
            std::vector<uint32_t> per_tensor;
            int64_t first = 0;
            for (int64_t i = 0; i < n; i++) {
                int64_t count = 0;
                while (first + count < static_cast<int64_t>(owners.size()) && owners[first + count] == i) count++;
                table.entries.insert(table.entries.end(), {io.read(partial, static_cast<uint64_t>(first) * 4), 0, 0,
                                                           io.write(norms, static_cast<uint64_t>(i) * 4), static_cast<uint64_t>(count), 0});
                per_tensor.push_back(static_cast<uint32_t>(i));
                per_tensor.push_back(0);
                first += count;
            }
            at::Tensor entries = upload_words(table.entries.data(), table.entries.size() * 8, norms.device());
            at::Tensor chunks = upload_words(per_tensor.data(), per_tensor.size() * 4, norms.device());
            kernels::MultiTensorForeach::Spec spec{.WG_x = MULTI_TENSOR_WG, .FOREACH_OP = static_cast<uint32_t>(ForeachOp::NORM), .SCALAR_LIST = 0};
            kernels::MultiTensorForeach::Push push{
                .table = io.read(entries),
                .chunks = io.read(chunks),
                .scalar_tensor = 0,
                .partial = 0,
                .scalar = 0.0f,
                .num_chunks = static_cast<uint32_t>(n),
            };
            dispatch_kernel(device, ShaderKey{torchvulkan::Kernel::MULTI_TENSOR_FOREACH, at::kFloat}, device->default_subgroup_size, spec, push, io,
                static_cast<uint32_t>(n));
            at::ScalarType out_dtype = dtype.value_or(self[0].scalar_type());
            return (out_dtype == at::kFloat ? norms : norms.to(out_dtype)).unbind(0);
        }
    }
    return at::native::foreach_tensor_norm_slow(self, ord, dtype);
}

} // namespace

// binary.cpp's _foreach_mul_.Tensor: the scalar on the device as a float, over a list it can take in one dispatch
bool torchvulkan::foreach_mul_tensor_multi_(at::TensorList self, const at::Tensor& scalar)
{
    if (self.empty() || scalar.numel() != 1) return false;
    at::Tensor s = scalar.reshape({1}).to(self[0].device(), at::kFloat).contiguous();
    return foreach_multi_tensor(ForeachOp::MUL_TENSOR, {.x = self, .scalar_tensor = &s});
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("_foreach_mul_.Scalar", &foreach_mul_scalar_vulkan_);
    m.impl("_foreach_add_.Scalar", &foreach_add_scalar_vulkan_);
    m.impl("_foreach_lerp_.Scalar", &foreach_lerp_scalar_vulkan_);
    m.impl("_foreach_addcmul_.Scalar", &foreach_addcmul_scalar_vulkan_);
    m.impl("_foreach_sqrt", &foreach_sqrt_vulkan);
    m.impl("_foreach_div_.ScalarList", &foreach_div_scalarlist_vulkan_);
    m.impl("_foreach_addcdiv_.ScalarList", &foreach_addcdiv_scalarlist_vulkan_);
    m.impl("_foreach_norm.Scalar", &foreach_norm_vulkan);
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
