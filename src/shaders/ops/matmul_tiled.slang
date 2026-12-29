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

static const uint TT_M = 128;
static const uint TT_N = 128;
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

uint4 load4(uint64_t base, uint element) { return loadAligned<16>((uint4*)(base + uint64_t(element) * 4)); }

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
    uint4 r[TT_ITEMS];

    [mutating] void fetch(uint t, uint k0, uint K)
    {
        [unroll] for (uint p = 0; p < TT_ITEMS; p++)
        {
            uint item = t + p * TT_THREADS;
            uint mn, k;
            if (k_contiguous) { mn = first + item / 4; k = k0 + 4 * (item % 4); }
            else { k = k0 + item / 32; mn = first + 4 * (item % 32); }
            // load unconditionally from a clamped address and select after: a load under a branch makes the
            // compiler wait for it at the branch's end, which serialises the tile's loads and defeats the prefetch
            bool inside = mn < limit && k < K;
            uint4 v = load4(base, inside ? (k_contiguous ? mn * along + k : k * along + mn) : 0);
            r[p] = inside ? v : uint4(0);
        }
    }

    void stash(uint t, bool is_a)
    {
        [unroll] for (uint p = 0; p < TT_ITEMS; p++)
        {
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
                uint at = (item / 32) * (TT_ROW / 4) + item % 32;
                if (is_a) tA[at] = r[p];
                else tB[at] = r[p];
            }
        }
    }
}

[shader("compute")]
[numthreads(8, 16, 1)]
void matmul_tiled_main<T : ITorchVulkan>( // built for float32 only; T matches the other matmul entry points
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
    a.base = pcs.tensor_a + uint64_t(batch) * pcs.strides_A.batch * 4;
    a.k_contiguous = TILED_A_MMAJOR == 0;
    a.along = a.k_contiguous ? pcs.strides_A.row : pcs.strides_A.col;
    a.first = m0;
    a.limit = pcs.M;
    b.base = pcs.tensor_b + uint64_t(batch) * pcs.strides_B.batch * 4;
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
                float4 x = bit_cast<float4>(tB[b_base + k * (TT_ROW / 4) + v * 8]);
                bv[4 * v] = x.x; bv[4 * v + 1] = x.y; bv[4 * v + 2] = x.z; bv[4 * v + 3] = x.w;
            }
            [ForceUnroll] for (int i = 0; i < 8; i++)
            {
                [ForceUnroll] for (int j = 0; j < 16; j++) acc[i][j] = fma(av[i], bv[j], acc[i][j]);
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
