module matmul_tiled;

import helpers.gemm_simd;

// A float32 matmul on 128 x 128 output tiles: 8 x 16 threads, each computing 8 rows by 16 columns (4 runs of 4, 32
// apart, so the 8 threads along N read neighbouring words of sB). Per K tile of 16, A and B are staged K-major in
// shared memory, each row padded by 4 words: an operand contiguous along M (A) or N (B) is stored as loaded, one
// contiguous along K is transposed on the way in. The next tile's loads are in registers while this one computes.
//
// Every load is 16 bytes: the host offers this kernel only where each operand's contiguous dim is a multiple of 4
// elements and its other strides are too (with 16-byte aligned bases), so a 4-element vector is wholly inside or
// wholly outside the matrix and outside ones read as zero. M, N and K are otherwise arbitrary.
//
// SPLIT_K > 1: z slice (batch * SPLIT_K + split) sums k_split of K into its own float32 slab of tensor_partial,
// [batch, SPLIT_K, M, N] (slab z), with no epilogue; the host sums the slabs.

// ids from 12: gemm_simd's run to 8 (WG_x, WG_y, HAS_BIAS, ACTIVATION and B_KMAJOR are its), matmul_simd's to 11
[[vk::constant_id(12)]] const uint TILED_A_MMAJOR = 0;
[[vk::constant_id(13)]] const uint SPLIT_K = 1;
// bfloat16 operands (native or emulated: the kernel only moves their bits): each 4-element load is 8 bytes, widened to
// float32 (the high half of a float32's bits) on its way to registers, so the rest of the kernel is the float32 one
[[vk::constant_id(15)]] const uint TILED_BF16 = 0;
static const uint TT_ELEM = TILED_BF16 == 1 ? 2 : 4; // bytes per element
// an operand whose contiguous dim (or another stride) isn't a multiple of 4 elements (a 7 x 7 convolution's 49
// positions) loads its 4-element runs one element at a time, each bounds-checked; the tile and the math are the same
[[vk::constant_id(16)]] const uint TILED_A_SCALAR = 0;
[[vk::constant_id(17)]] const uint TILED_B_SCALAR = 0;

// a narrow tile, 128 x 32 (each thread 8 rows by one run of 4 columns), for products with few columns (a LoRA's rank)
[[vk::constant_id(18)]] const uint TILED_NARROW = 0;

static const uint TT_M = 128;
static const uint TT_N = TILED_NARROW == 1 ? 32 : 128;
static const uint TT_RUNS = TT_N / 32; // runs of 4 columns per thread (4, or 1 when narrow)
static const uint TT_K = 16;
static const uint TT_ROW = 128 + 4; // words per K row of sA and sB
static const uint TT_THREADS = 128;
static const uint TT_ITEMS = TT_M * TT_K / 4 / TT_THREADS; // 4-element loads per thread per operand (4)

static groupshared uint4 tA[TT_K * TT_ROW / 4];
static groupshared uint4 tB[TT_K * TT_ROW / 4];

struct MatmulTiledPushConstants
{
    uint64_t tensor_a;
    uint64_t tensor_b;
    uint64_t tensor_out;
    uint64_t tensor_bias;
    uint64_t tensor_partial;
    TensorStrides strides_A;
    TensorStrides strides_B;
    TensorStrides strides_C;
    TensorStrides strides_bias;
    uint M;
    uint N;
    uint K;
    uint k_split;
    float alpha;
    float beta;
}

uint4 load4(uint64_t base, uint element)
{
    if (TILED_BF16 == 1)
    {
        uint2 v = loadAligned<8>((uint2*)(base + uint64_t(element) * 2));
        return uint4(v.x << 16, v.x & 0xffff0000u, v.y << 16, v.y & 0xffff0000u);
    }
    return loadAligned<16>((uint4*)(base + uint64_t(element) * 4));
}

// one element as float32 bits; a bfloat16 is read through the aligned word holding it (buffers start aligned and are
// rounded up to whole words, so the word is inside the buffer)
uint load1(uint64_t base, uint element)
{
    if (TILED_BF16 == 1)
    {
        uint64_t at = base + uint64_t(element) * 2;
        uint w = loadAligned<4>((uint*)(at & ~uint64_t(3)));
        return (at & 2) != 0 ? (w & 0xffff0000u) : (w << 16);
    }
    return loadAligned<4>((uint*)(base + uint64_t(element) * 4));
}

// one operand's share of a tile, staged in registers between the global read and the shared-memory write.
// K-contiguous (A, or a K-major B): item i is row i / 4 of the tile, k 4 * (i % 4) .. +4, so 4 lanes read one row's
// 64 contiguous bytes. MN-contiguous (an M-major A, an N-major B): item i is K row i / 32, columns 4 * (i % 32) .. +4.
struct Operand
{
    uint64_t base; // this batch's first element
    uint along;    // stride between rows of the tile's outer dim (M or N for K-contiguous; K for MN-contiguous)
    uint first;    // the tile's first row or column (m0 or n0)
    uint limit;    // M or N
    bool k_contiguous;
    bool scalar;   // load element by element (TILED_A_SCALAR / TILED_B_SCALAR)
    uint items;    // 4-element loads per thread: TT_ITEMS, or one for a narrow tile's B
    uint per_row;  // MN-contiguous: loads per K row of the tile (32, or 8 for a narrow tile's B)
    uint4 r[TT_ITEMS];

    [mutating] void fetch(uint t, uint k0, uint K)
    {
        [unroll] for (uint p = 0; p < TT_ITEMS; p++)
        {
            if (p >= items) continue;
            uint item = t + p * TT_THREADS;
            uint mn, k;
            if (k_contiguous) { mn = first + item / 4; k = k0 + 4 * (item % 4); }
            else { k = k0 + item / per_row; mn = first + 4 * (item % per_row); }
            // load unconditionally from a clamped address and select after: a load under a branch makes the
            // compiler wait for it at the branch's end, which serialises the tile's loads and defeats the prefetch
            if (scalar)
            {
                [unroll] for (uint q = 0; q < 4; q++)
                {
                    uint mq = k_contiguous ? mn : mn + q, kq = k_contiguous ? k + q : k;
                    bool in_q = mq < limit && kq < K;
                    uint e = load1(base, in_q ? (k_contiguous ? mq * along + kq : kq * along + mq) : 0);
                    r[p][q] = in_q ? e : 0u;
                }
                continue;
            }
            bool inside = mn < limit && k < K;
            uint4 v = load4(base, inside ? (k_contiguous ? mn * along + k : k * along + mn) : 0);
            r[p] = inside ? v : uint4(0);
        }
    }

    void stash(uint t, bool is_a)
    {
        [unroll] for (uint p = 0; p < TT_ITEMS; p++)
        {
            if (p >= items) continue;
            uint item = t + p * TT_THREADS;
            if (k_contiguous)
            {
                uint mn = item / 4, k = 4 * (item % 4);
                [unroll] for (uint q = 0; q < 4; q++)
                {
                    uint w = (k + q) * TT_ROW + mn;
                    if (is_a) tA[w / 4][w % 4] = r[p][q];
                    else tB[w / 4][w % 4] = r[p][q];
                }
            }
            else
            {
                uint at = (item / per_row) * (TT_ROW / 4) + item % per_row;
                if (is_a) tA[at] = r[p];
                else tB[at] = r[p];
            }
        }
    }
}

[shader("compute")]
[numthreads(8, 16, 1)]
void matmul_tiled_main<T : ITorchVulkan>( // built for float32 and bfloat16; T matches the other matmul entry points
    uint3 li : SV_GroupThreadID,
    uint3 wg : SV_GroupID,
    uniform MatmulTiledPushConstants pcs) where T.Accum == float
{
    uint batch = wg.z / SPLIT_K;
    uint split = wg.z % SPLIT_K;
    uint m0 = wg.y * TT_M, n0 = wg.x * TT_N;
    uint t = li.y * 8 + li.x;
    uint k_begin = SPLIT_K > 1 ? split * pcs.k_split : 0;
    uint k_end = SPLIT_K > 1 ? min(pcs.K, k_begin + pcs.k_split) : pcs.K;

    Operand a, b;
    a.base = pcs.tensor_a + uint64_t(batch) * pcs.strides_A.batch * TT_ELEM;
    a.k_contiguous = TILED_A_MMAJOR == 0;
    a.along = a.k_contiguous ? pcs.strides_A.row : pcs.strides_A.col;
    a.first = m0;
    a.limit = pcs.M;
    a.scalar = TILED_A_SCALAR == 1;
    a.items = TT_ITEMS;
    a.per_row = 32;
    b.scalar = TILED_B_SCALAR == 1;
    b.items = TT_N * TT_K / 4 / TT_THREADS;
    b.per_row = TT_N / 4;
    b.base = pcs.tensor_b + uint64_t(batch) * pcs.strides_B.batch * TT_ELEM;
    b.k_contiguous = B_KMAJOR == 1;
    b.along = b.k_contiguous ? pcs.strides_B.col : pcs.strides_B.row;
    b.first = n0;
    b.limit = pcs.N;

    float acc[8][16];
    [ForceUnroll] for (int i = 0; i < 8; i++) { [ForceUnroll] for (int j = 0; j < 16; j++) acc[i][j] = 0.0; }

    uint a_base = li.y * 2; // this thread's 8 rows: 2 uint4s of a K row of tA
    uint b_base = li.x;     // its 16 columns: uint4s b_base, + 8, + 16, + 24 of a K row of tB

    if (k_begin < k_end)
    {
        a.fetch(t, k_begin, k_end);
        b.fetch(t, k_begin, k_end);
        a.stash(t, true);
        b.stash(t, false);
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint k0 = k_begin; k0 < k_end; k0 += TT_K)
    {
        bool more = k0 + TT_K < k_end;
        if (more)
        {
            a.fetch(t, k0 + TT_K, k_end);
            b.fetch(t, k0 + TT_K, k_end);
        }

        [loop] for (uint k = 0; k < TT_K; k++)
        {
            float av[8], bv[16];
            [ForceUnroll] for (int v = 0; v < 2; v++)
            {
                float4 x = bit_cast<float4>(tA[a_base + k * (TT_ROW / 4) + v]);
                av[4 * v] = x.x; av[4 * v + 1] = x.y; av[4 * v + 2] = x.z; av[4 * v + 3] = x.w;
            }
            [ForceUnroll] for (int v = 0; v < 4; v++)
            {
                if (v >= TT_RUNS) continue;
                float4 x = bit_cast<float4>(tB[b_base + k * (TT_ROW / 4) + v * 8]);
                bv[4 * v] = x.x; bv[4 * v + 1] = x.y; bv[4 * v + 2] = x.z; bv[4 * v + 3] = x.w;
            }
            [ForceUnroll] for (int i = 0; i < 8; i++)
            {
                [ForceUnroll] for (int j = 0; j < 16; j++) if (j < 4 * TT_RUNS) acc[i][j] = fma(av[i], bv[j], acc[i][j]);
            }
        }

        if (more)
        {
            GroupMemoryBarrierWithGroupSync();
            a.stash(t, true);
            b.stash(t, false);
            GroupMemoryBarrierWithGroupSync();
        }
    }

    AccumMatrix<T> bias = AccumMatrix<T>(pcs.tensor_bias, pcs.strides_bias);
    AccumMatrix<T> out = AccumMatrix<T>(pcs.tensor_out, pcs.strides_C);
    [ForceUnroll] for (int i = 0; i < 8; i++)
    {
        uint row = m0 + li.y * 8 + i;
        if (row >= pcs.M) continue;
        [ForceUnroll] for (int j = 0; j < 16; j++)
        {
            if (j >= 4 * TT_RUNS) continue;
            uint col = n0 + 32 * (j / 4) + 4 * li.x + j % 4;
            if (col >= pcs.N) continue;
            if (SPLIT_K > 1)
            {
                uint64_t at = (uint64_t(wg.z) * pcs.M + row) * pcs.N + col;
                ((float*)pcs.tensor_partial)[at] = acc[i][j];
                continue;
            }
            float value = acc[i][j] * pcs.alpha;
            if (HAS_BIAS == 1) value = value + bias.load(batch, row, col) * pcs.beta;
            out.store(batch, row, col, Activation<float>.eval(value));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// float16 with packed half-precision math (v_pk_fma_f16: two multiply-adds per lane per instruction), for devices
// without cooperative matrices or a mixed-precision dot product. The same 128 x 128 tiles and threads; K tiles of 32,
// staged as half pairs: a K row of hA holds words (row 2i, row 2i + 1), of hB words (col 2j, col 2j + 1). Products and
// TH_FLUSH-term partial sums are rounded to half; every TH_FLUSH k steps the partial sums are added to float32
// accumulators, so a long K keeps float32 accumulation. The host offers this kernel only when the caller allows
// reduced-precision float16 matmuls. Products of small operands (gradients) would land in the half subnormals or at
// zero, so each K tile scales A by a power of two taken from the tile's largest |A| and |B| (exact), divided out in float32.
//
// Loads are 16 bytes (8 halves): each operand's contiguous dim and other strides are multiples of 8 elements.

[[vk::constant_id(14)]] const uint TILED_PREFETCH = 1;

static const uint TH_K = 32;
static const uint TH_ROW = 64 + 4; // words (half pairs) per K row of hA and hB
static const uint TH_ITEMS = TT_M * TH_K / 8 / TT_THREADS; // 8-half loads per thread per operand (4)
static const uint TH_FLUSH = 16;

static groupshared uint4 hA[TH_K * TH_ROW / 4];
static groupshared uint4 hB[TH_K * TH_ROW / 4];
// largest |half| bits of A (.x) and B (.y) in a K tile; two slots, one cleared while the other is read
static groupshared uint hMax[4];

uint maxHalfBits(uint4 v, uint m)
{
    uint4 x = max(v & 0x7fffu, (v >> 16) & 0x7fffu);
    return max(m, max(max(x.x, x.y), max(x.z, x.w)));
}

// the power of two for A: |A| 2^e stays below 2^15, and TH_FLUSH products of A 2^e and B below 2^15
int tileScale(uint ma, uint mb)
{
    if (ma >= 0x7c00 || mb >= 0x7c00 || ma == 0 || mb == 0) return 0; // inf and nan pass through
    int ea = int(max(ma >> 10, 1u)) - 14, eb = int(max(mb >> 10, 1u)) - 14; // |x| < 2^e
    return clamp(min(15 - ea, 11 - ea - eb), -14, 15);
}

uint4 load8h(uint64_t base, uint element) { return loadAligned<16>((uint4*)(base + uint64_t(element) * 2)); }

// K-contiguous: item i (of half as many) covers rows 2 (i / 4), + 1 of the tile, k 8 * (i % 4) .. +8, so a stash can
// pair the two rows' halves into words. MN-contiguous: item i is K row i / 16, columns 8 * (i % 16) .. +8.
struct OperandH
{
    uint64_t base;
    uint along;
    uint first;
    uint limit;
    bool k_contiguous;
    uint4 r[TH_ITEMS];

    [mutating] void fetch(uint t, uint k0, uint K)
    {
        if (k_contiguous)
        {
            [unroll] for (uint p = 0; p < TH_ITEMS / 2; p++)
            {
                uint item = t + p * TT_THREADS;
                uint row = first + 2 * (item / 4), k = k0 + 8 * (item % 4);
                [unroll] for (uint w = 0; w < 2; w++)
                {
                    bool inside = row + w < limit && k < K;
                    uint4 v = load8h(base, inside ? (row + w) * along + k : 0);
                    r[2 * p + w] = inside ? v : uint4(0);
                }
            }
        }
        else
        {
            [unroll] for (uint p = 0; p < TH_ITEMS; p++)
            {
                uint item = t + p * TT_THREADS;
                uint k = k0 + item / 16, mn = first + 8 * (item % 16);
                bool inside = mn < limit && k < K;
                uint4 v = load8h(base, inside ? k * along + mn : 0);
                r[p] = inside ? v : uint4(0);
            }
        }
    }

    void stash(uint t, bool is_a, uint slot)
    {
        uint m = 0;
        [unroll] for (uint p = 0; p < TH_ITEMS; p++) m = maxHalfBits(r[p], m);
        InterlockedMax(hMax[2 * slot + (is_a ? 0 : 1)], m);
        if (k_contiguous)
        {
            [unroll] for (uint p = 0; p < TH_ITEMS / 2; p++)
            {
                uint item = t + p * TT_THREADS;
                uint pair = item / 4, k = 8 * (item % 4);
                [unroll] for (uint q = 0; q < 8; q++)
                {
                    uint x = r[2 * p][q / 2], y = r[2 * p + 1][q / 2];
                    uint word = (q % 2 == 0) ? ((x & 0xffffu) | (y << 16)) : ((x >> 16) | (y & 0xffff0000u));
                    uint w = (k + q) * TH_ROW + pair;
                    if (is_a) hA[w / 4][w % 4] = word;
                    else hB[w / 4][w % 4] = word;
                }
            }
        }
        else
        {
            [unroll] for (uint p = 0; p < TH_ITEMS; p++)
            {
                uint item = t + p * TT_THREADS;
                uint at = (item / 16) * (TH_ROW / 4) + item % 16;
                if (is_a) hA[at] = r[p];
                else hB[at] = r[p];
            }
        }
    }
}

[shader("compute")]
[numthreads(8, 16, 1)]
void matmul_tiled_half_main<T : ITorchVulkan>( // built for float16 only
    uint3 li : SV_GroupThreadID,
    uint3 wg : SV_GroupID,
    uniform MatmulTiledPushConstants pcs) where T.Accum == float
{
    uint batch = wg.z / SPLIT_K;
    uint split = wg.z % SPLIT_K;
    uint m0 = wg.y * TT_M, n0 = wg.x * 128;
    uint t = li.y * 8 + li.x;
    uint k_begin = SPLIT_K > 1 ? split * pcs.k_split : 0;
    uint k_end = SPLIT_K > 1 ? min(pcs.K, k_begin + pcs.k_split) : pcs.K;

    OperandH a, b;
    a.base = pcs.tensor_a + uint64_t(batch) * pcs.strides_A.batch * 2;
    a.k_contiguous = TILED_A_MMAJOR == 0;
    a.along = a.k_contiguous ? pcs.strides_A.row : pcs.strides_A.col;
    a.first = m0;
    a.limit = pcs.M;
    b.base = pcs.tensor_b + uint64_t(batch) * pcs.strides_B.batch * 2;
    b.k_contiguous = B_KMAJOR == 1;
    b.along = b.k_contiguous ? pcs.strides_B.col : pcs.strides_B.row;
    b.first = n0;
    b.limit = pcs.N;

    float acc[8][16];
    [ForceUnroll] for (int i = 0; i < 8; i++) { [ForceUnroll] for (int j = 0; j < 16; j++) acc[i][j] = 0.0; }

    uint a_base = li.y; // this thread's 8 rows: one uint4 (4 row pairs) of a K row of hA
    uint b_base = li.x; // its 16 columns: uint4s b_base and b_base + 8 (8 column pairs) of a K row of hB

    if (t < 4) hMax[t] = 0;
    GroupMemoryBarrierWithGroupSync();
    uint slot = 0;
    if (k_begin < k_end)
    {
        a.fetch(t, k_begin, k_end);
        b.fetch(t, k_begin, k_end);
        a.stash(t, true, slot);
        b.stash(t, false, slot);
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint k0 = k_begin; k0 < k_end; k0 += TH_K)
    {
        bool more = k0 + TH_K < k_end;
        if (TILED_PREFETCH == 1 && more)
        {
            a.fetch(t, k0 + TH_K, k_end);
            b.fetch(t, k0 + TH_K, k_end);
        }
        int e = tileScale(hMax[2 * slot], hMax[2 * slot + 1]);
        half2 up = half2(half(asfloat(uint(127 + e) << 23)));
        float down = asfloat(uint(127 - e) << 23);
        if (t < 2) hMax[2 * (1 - slot) + t] = 0;

        [loop] for (uint kf = 0; kf < TH_K; kf += TH_FLUSH)
        {
            half2 part[8][8];
            [ForceUnroll] for (int i = 0; i < 8; i++) { [ForceUnroll] for (int j = 0; j < 8; j++) part[i][j] = half2(half(0.0)); }
            [ForceUnroll] for (uint k = 0; k < TH_FLUSH; k++)
            {
                uint4 aw = hA[a_base + (kf + k) * (TH_ROW / 4)];
                half2 bv[8];
                [ForceUnroll] for (uint v = 0; v < 2; v++)
                {
                    uint4 bw = hB[b_base + (kf + k) * (TH_ROW / 4) + v * 8];
                    [ForceUnroll] for (uint q = 0; q < 4; q++) bv[v * 4 + q] = bit_cast<half2>(bw[q]);
                }
                [ForceUnroll] for (uint i = 0; i < 4; i++)
                {
                    half2 av = bit_cast<half2>(aw[i]) * up;
                    [ForceUnroll] for (uint j = 0; j < 8; j++)
                    {
                        part[2 * i][j] = fma(bv[j], av.xx, part[2 * i][j]);
                        part[2 * i + 1][j] = fma(bv[j], av.yy, part[2 * i + 1][j]);
                    }
                }
            }
            [ForceUnroll] for (int i = 0; i < 8; i++)
            {
                [ForceUnroll] for (int j = 0; j < 8; j++)
                {
                    acc[i][2 * j] = fma(float(part[i][j].x), down, acc[i][2 * j]);
                    acc[i][2 * j + 1] = fma(float(part[i][j].y), down, acc[i][2 * j + 1]);
                }
            }
        }

        if (more)
        {
            if (TILED_PREFETCH == 0)
            {
                a.fetch(t, k0 + TH_K, k_end);
                b.fetch(t, k0 + TH_K, k_end);
            }
            GroupMemoryBarrierWithGroupSync();
            slot = 1 - slot;
            a.stash(t, true, slot);
            b.stash(t, false, slot);
            GroupMemoryBarrierWithGroupSync();
        }
    }

    AccumMatrix<T> bias = AccumMatrix<T>(pcs.tensor_bias, pcs.strides_bias);
    AccumMatrix<T> out = AccumMatrix<T>(pcs.tensor_out, pcs.strides_C);
    [ForceUnroll] for (int i = 0; i < 8; i++)
    {
        uint row = m0 + li.y * 8 + i;
        if (row >= pcs.M) continue;
        [ForceUnroll] for (int j = 0; j < 16; j++)
        {
            // column j of this thread: pair j / 2 of its 8, which sit in uint4 (j / 8) of its two
            uint col = n0 + 64 * (j / 8) + 8 * li.x + j % 8;
            if (col >= pcs.N) continue;
            if (SPLIT_K > 1)
            {
                uint64_t at = (uint64_t(wg.z) * pcs.M + row) * pcs.N + col;
                ((float*)pcs.tensor_partial)[at] = acc[i][j];
                continue;
            }
            float value = acc[i][j] * pcs.alpha;
            if (HAS_BIAS == 1) value = value + bias.load(batch, row, col) * pcs.beta;
            out.store(batch, row, col, Activation<float>.eval(value));
        }
    }
}
