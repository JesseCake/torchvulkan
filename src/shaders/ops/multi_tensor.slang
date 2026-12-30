module multi_tensor;

__exported import core.dtype;
import core.indexing;

// Kernels over a list of tensors in one dispatch (the _amp_foreach_* and _fused_* optimizer ops). The host uploads a
// table of each tensor's addresses and element count, and a list of chunks: one workgroup per chunk of CHUNK elements
// of one tensor, so a list of many small tensors costs one dispatch, not one per tensor (or ten, decomposed).

[[vk::constant_id(0)]] public const uint WG_x = 0;
// adam: 0 Adam (weight decay added to the gradient), 1 AdamW (decoupled weight decay)
[[vk::constant_id(1)]] public const uint ADAMW = 0;
[[vk::constant_id(2)]] public const uint AMSGRAD = 0;
[[vk::constant_id(3)]] public const uint MAXIMIZE = 0;
[[vk::constant_id(4)]] public const uint HAS_GRAD_SCALE = 0;
[[vk::constant_id(5)]] public const uint HAS_FOUND_INF = 0;
// lr is a 1-element float tensor (the .tensor_lr overloads) instead of the push constant
[[vk::constant_id(6)]] public const uint LR_TENSOR = 0;

// foreach: which elementwise op (FOREACH_* below), and whether each tensor's scalar comes from its table entry
[[vk::constant_id(7)]] public const uint FOREACH_OP = 0;
[[vk::constant_id(8)]] public const uint SCALAR_LIST = 0;

public static const uint ITEMS = 16; // elements per thread per chunk
// uint64 entries per tensor in the table: param, grad, exp_avg, exp_avg_sq, max_exp_avg_sq, step, numel, unused
static const uint ADAM_STRIDE = 8;
// unscale: grad, numel
static const uint UNSCALE_STRIDE = 2;

public struct MultiTensorPushConstants
{
    public uint64_t table;
    public uint64_t chunks;    // a uint pair per chunk: tensor index, first element
    public uint64_t scale;     // unscale: inv_scale; adam: grad_scale (float tensors, 1 element)
    public uint64_t found_inf; // float tensor, 1 element
    public uint64_t lr_tensor;
    public uint64_t beta1;     // float64 bits
    public uint64_t beta2;
    public float lr;
    public float weight_decay;
    public float eps;
    public uint num_chunks;
}

// grads *= inv_scale, and found_inf = 1 if any of them was inf or nan (as CUDA's, they are scaled either way)
[shader("compute")]
[numthreads(WG_x, 1, 1)]
void multi_tensor_unscale_main<T : ITorchVulkan>(
    uint3 group_id : SV_GroupID,
    uint3 lid : SV_GroupThreadID,
    uniform MultiTensorPushConstants pcs) where T.Accum == float
{
    uint chunk = flat_group(group_id);
    if (chunk >= pcs.num_chunks) return;
    uint2 c = ((uint2*)pcs.chunks)[chunk];
    uint64_t* entry = (uint64_t*)pcs.table + c.x * UNSCALE_STRIDE;
    uint64_t grad = entry[0];
    uint64_t end = min(entry[1], uint64_t(c.y) + WG_x * ITEMS);
    float inv_scale = *(float*)pcs.scale;

    bool bad = false;
    [unroll] for (uint i = 0; i < ITEMS; i++)
    {
        uint64_t e = uint64_t(c.y) + i * WG_x + lid.x;
        if (e < end)
        {
            float g = T.load(grad, e).toAccum();
            bad = bad || !isfinite(g);
            T.store(grad, e, T.fromAccum(g * inv_scale));
        }
    }
    // 1.0f's bits are the largest found_inf takes, and 0.0f's the smallest: an atomic max of the bits sets it
    if (WaveActiveAnyTrue(bad) && WaveIsFirstLane()) ((Atomic<uint>*)pcs.found_inf)[0].max(0x3f800000u);
}

// beta ** step in float64 by squaring: multiplies only, which SPIR-V has for float64 without a math library, and
// closer than a float32 pow, whose ulps 1 - beta ** step (0.001 at step 1 for beta 0.999) would magnify
double powSteps(double beta, float step)
{
    double result = 1.0;
    uint n = uint(step);
    for (; n != 0; n >>= 1)
    {
        if ((n & 1) != 0) result *= beta;
        beta *= beta;
    }
    return result;
}

// Adam and AdamW in the order of CUDA's fused kernel (FusedAdamMathFunctor), in float32 for every dtype
[shader("compute")]
[numthreads(WG_x, 1, 1)]
void multi_tensor_adam_main<T : ITorchVulkan>(
    uint3 group_id : SV_GroupID,
    uint3 lid : SV_GroupThreadID,
    uniform MultiTensorPushConstants pcs) where T.Accum == float
{
    uint chunk = flat_group(group_id);
    if (chunk >= pcs.num_chunks) return;
    if (HAS_FOUND_INF == 1 && *(float*)pcs.found_inf == 1.0f) return;

    uint2 c = ((uint2*)pcs.chunks)[chunk];
    uint64_t* entry = (uint64_t*)pcs.table + c.x * ADAM_STRIDE;
    uint64_t param = entry[0], grad = entry[1], exp_avg = entry[2], exp_avg_sq = entry[3], max_exp_avg_sq = entry[4];
    float step = *(float*)entry[5];
    uint64_t end = min(entry[6], uint64_t(c.y) + WG_x * ITEMS);

    float lr = LR_TENSOR == 1 ? *(float*)pcs.lr_tensor : pcs.lr;
    double bias_correction1 = 1.0 - powSteps(bit_cast<double>(pcs.beta1), step);
    double bias_correction2 = 1.0 - powSteps(bit_cast<double>(pcs.beta2), step);
    float step_size = float(double(lr) / bias_correction1);
    float bias_correction2_sqrt = float(sqrt(bias_correction2));
    float beta1 = float(bit_cast<double>(pcs.beta1));
    float beta2 = float(bit_cast<double>(pcs.beta2));
    float grad_scale = HAS_GRAD_SCALE == 1 ? *(float*)pcs.scale : 1.0f;

    [unroll] for (uint i = 0; i < ITEMS; i++)
    {
        uint64_t e = uint64_t(c.y) + i * WG_x + lid.x;
        if (e >= end) continue;
        float p = T.load(param, e).toAccum();
        float g = T.load(grad, e).toAccum();
        float m = T.load(exp_avg, e).toAccum();
        float v = T.load(exp_avg_sq, e).toAccum();
        if (HAS_GRAD_SCALE == 1)
        {
            g = g / grad_scale;
            T.store(grad, e, T.fromAccum(g));
        }
        if (MAXIMIZE == 1) g = -g;
        if (pcs.weight_decay != 0.0f)
        {
            if (ADAMW == 1) p -= lr * pcs.weight_decay * p;
            else g += p * pcs.weight_decay;
        }
        m = beta1 * m + (1.0f - beta1) * g;
        v = beta2 * v + (1.0f - beta2) * g * g;
        float second = v;
        if (AMSGRAD == 1)
        {
            second = max(T.load(max_exp_avg_sq, e).toAccum(), v);
            T.store(max_exp_avg_sq, e, T.fromAccum(second));
        }
        float denom = sqrt(second) / bias_correction2_sqrt + pcs.eps;
        p -= step_size * m / denom;
        T.store(param, e, T.fromAccum(p));
        T.store(exp_avg, e, T.fromAccum(m));
        T.store(exp_avg_sq, e, T.fromAccum(v));
    }
}

// _foreach_* ops: x (written in place, or read when the op has an output list), y and z (read), out, numel, and the
// tensor's own scalar as float bits (SCALAR_LIST), per tensor. Math in float32 for every dtype, as torch's opmath.
static const uint FOREACH_STRIDE = 6;
static const uint FOREACH_MUL = 0;        // x *= s
static const uint FOREACH_ADD = 1;        // x += s
static const uint FOREACH_LERP = 2;       // x = lerp(x, y, s), torch's two-sided form
static const uint FOREACH_ADDCMUL = 3;    // x += s * y * z
static const uint FOREACH_SQRT = 4;       // out = sqrt(x)
static const uint FOREACH_DIV = 5;        // x /= s
static const uint FOREACH_ADDCDIV = 6;    // x += s * y / z
static const uint FOREACH_MUL_TENSOR = 7; // x *= the float in scalar_tensor
static const uint FOREACH_SUMSQ = 8;      // partial[chunk] = sum of x * x over the chunk
static const uint FOREACH_NORM = 9;       // one workgroup per tensor: out[0] = sqrt(sum of its numel partials at x)

public struct ForeachPushConstants
{
    public uint64_t table;
    public uint64_t chunks;        // a uint pair per chunk: tensor index, first element
    public uint64_t scalar_tensor; // FOREACH_MUL_TENSOR: float tensor, 1 element
    public uint64_t partial;       // FOREACH_SUMSQ: a float per chunk
    public float scalar;
    public uint num_chunks;
}

static groupshared float foreachSums[32];

[shader("compute")]
[numthreads(WG_x, 1, 1)]
void multi_tensor_foreach_main<T : ITorchVulkan>(
    uint3 group_id : SV_GroupID,
    uint3 lid : SV_GroupThreadID,
    uniform ForeachPushConstants pcs) where T.Accum == float
{
    uint chunk = flat_group(group_id);
    if (chunk >= pcs.num_chunks) return; // the whole workgroup: chunk is uniform
    uint2 c = ((uint2*)pcs.chunks)[chunk];
    uint64_t* entry = (uint64_t*)pcs.table + c.x * FOREACH_STRIDE;
    if (FOREACH_OP == FOREACH_NORM)
    {
        float part = 0.0f;
        for (uint64_t e = lid.x; e < entry[4]; e += WG_x) part += ((float*)entry[0])[e];
        float w = WaveActiveSum(part);
        uint lanes = WaveGetLaneCount();
        if (WaveIsFirstLane()) foreachSums[lid.x / lanes] = w;
        GroupMemoryBarrierWithGroupSync();
        if (lid.x == 0)
        {
            float total = 0.0f;
            for (uint i = 0; i < WG_x / lanes; i++) total += foreachSums[i];
            *(float*)entry[3] = sqrt(total);
        }
        return;
    }
    uint64_t x = entry[0], y = entry[1], z = entry[2], out = entry[3];
    uint64_t end = min(entry[4], uint64_t(c.y) + WG_x * ITEMS);
    float s = SCALAR_LIST == 1 ? bit_cast<float>(uint(entry[5])) : pcs.scalar;
    if (FOREACH_OP == FOREACH_MUL_TENSOR) s = *(float*)pcs.scalar_tensor;

    float sum = 0.0f;
    [unroll] for (uint i = 0; i < ITEMS; i++)
    {
        uint64_t e = uint64_t(c.y) + i * WG_x + lid.x;
        if (e >= end) continue;
        float v = T.load(x, e).toAccum();
        if (FOREACH_OP == FOREACH_SUMSQ) { sum += v * v; continue; }
        float r = v;
        if (FOREACH_OP == FOREACH_MUL || FOREACH_OP == FOREACH_MUL_TENSOR) r = v * s;
        else if (FOREACH_OP == FOREACH_ADD) r = v + s;
        else if (FOREACH_OP == FOREACH_LERP)
        {
            float d = T.load(y, e).toAccum() - v;
            r = abs(s) < 0.5f ? v + s * d : T.load(y, e).toAccum() - d * (1.0f - s);
        }
        else if (FOREACH_OP == FOREACH_ADDCMUL) r = v + s * T.load(y, e).toAccum() * T.load(z, e).toAccum();
        else if (FOREACH_OP == FOREACH_SQRT) r = sqrt(v);
        else if (FOREACH_OP == FOREACH_DIV) r = v / s;
        else if (FOREACH_OP == FOREACH_ADDCDIV) r = v + s * (T.load(y, e).toAccum() / T.load(z, e).toAccum());
        T.store(FOREACH_OP == FOREACH_SQRT ? out : x, e, T.fromAccum(r));
    }
    if (FOREACH_OP == FOREACH_SUMSQ)
    {
        float w = WaveActiveSum(sum);
        uint lanes = WaveGetLaneCount();
        if (WaveIsFirstLane()) foreachSums[lid.x / lanes] = w;
        GroupMemoryBarrierWithGroupSync();
        if (lid.x == 0)
        {
            float total = 0.0f;
            for (uint i = 0; i < WG_x / lanes; i++) total += foreachSums[i];
            ((float*)pcs.partial)[chunk] = total;
        }
    }
}
