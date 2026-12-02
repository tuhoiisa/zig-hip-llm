#define LDS_BARRIER() do { __asm__ __volatile__("s_wait_dscnt 0" ::: "memory"); __builtin_amdgcn_s_barrier(); } while(0)
// Native RDNA 4 (gfx1200) Wave64 Decode Kernels for Inkling-2-Mini (inkling2_loop)
// Compiled with: zig clang -target amdgcn-amd-amdhsa -mcpu=gfx1200 -mwavefrontsize64 -O3

typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef short int16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
typedef _Float16 half;
typedef float float4 __attribute__((ext_vector_type(4)));
typedef uint32_t uint2 __attribute__((ext_vector_type(2)));
typedef uint32_t uint4 __attribute__((ext_vector_type(4)));

static inline float bf16_to_f32(uint16_t h) {
    union { uint32_t u; float f; } v;
    v.u = ((uint32_t)h) << 16;
    return v.f;
}

#define WAVE_SIZE 64
#define BLOCK_THREADS 256
#define WARPS_PER_BLOCK 4

#define DPP_F32(val, ctrl, rm, bm, bc) ({ \
    union { float f; int i; } _in, _out; \
    _in.f = (val); \
    _out.i = __builtin_amdgcn_update_dpp(0, _in.i, (ctrl), (rm), (bm), (bc)); \
    _out.f; \
})

#define DPP_MAX_F32(val, ctrl) ({ \
    union { float f; int i; } _in, _out; \
    _in.f = (val); \
    _out.i = __builtin_amdgcn_update_dpp(_in.i, _in.i, (ctrl), 0xf, 0xf, 0); \
    _out.f > (val) ? _out.f : (val); \
})

static inline float wave64_sum(float val) {
    val += DPP_F32(val, 0xB1, 0xf, 0xf, 1);
    val += DPP_F32(val, 0x4E, 0xf, 0xf, 1);
    val += DPP_F32(val, 0x104, 0xf, 0xf, 1);
    val += DPP_F32(val, 0x108, 0xf, 0xf, 1);
    union { float f; int i; } u, p;
    u.f = val;
    p.i = __builtin_amdgcn_permlanex16(u.i, u.i, 0, 0, 0, 0);
    val += p.f;
    u.f = val;
    p.i = __builtin_amdgcn_permlane64(u.i);
    val += p.f;
    u.f = val;
    u.i = __builtin_amdgcn_readfirstlane(u.i);
    return u.f;
}

static inline float subwave16_sum(float val) {
    val += DPP_F32(val, 0xB1, 0xf, 0xf, 1);
    val += DPP_F32(val, 0x4E, 0xf, 0xf, 1);
    val += DPP_F32(val, 0x104, 0xf, 0xf, 1);
    val += DPP_F32(val, 0x108, 0xf, 0xf, 1);
    return val;
}

static inline float subwave8_sum(float val) {
    val += DPP_F32(val, 0xB1, 0xf, 0xf, 1);
    val += DPP_F32(val, 0x4E, 0xf, 0xf, 1);
    val += DPP_F32(val, 0x104, 0xf, 0xf, 1);
    return val;
}

static inline float subwave4_sum(float val) {
    val += DPP_F32(val, 0xB1, 0xf, 0xf, 1);
    val += DPP_F32(val, 0x4E, 0xf, 0xf, 1);
    return val;
}

static inline float wave32_max(float val) {
    val = DPP_MAX_F32(val, 0xB1);
    val = DPP_MAX_F32(val, 0x4E);
    val = DPP_MAX_F32(val, 0x104);
    val = DPP_MAX_F32(val, 0x108);
    union { float f; int i; } u, p;
    u.f = val;
    p.i = __builtin_amdgcn_permlanex16(u.i, u.i, 0, 0, 0, 0);
    val = p.f > val ? p.f : val;
    u.f = val;
    u.i = __builtin_amdgcn_readfirstlane(u.i);
    return u.f;
}

static inline float wave64_max(float val) {
    val = DPP_MAX_F32(val, 0xB1);
    val = DPP_MAX_F32(val, 0x4E);
    val = DPP_MAX_F32(val, 0x104);
    val = DPP_MAX_F32(val, 0x108);
    union { float f; int i; } u, p;
    u.f = val;
    p.i = __builtin_amdgcn_permlanex16(u.i, u.i, 0, 0, 0, 0);
    val = p.f > val ? p.f : val;
    u.f = val;
    p.i = __builtin_amdgcn_permlane64(u.i);
    val = p.f > val ? p.f : val;
    u.f = val;
    u.i = __builtin_amdgcn_readfirstlane(u.i);
    return u.f;
}

static inline float fast_tanhf(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    float e = __builtin_expf(2.0f * x);
    return (e - 1.0f) / (e + 1.0f);
}

static inline float fp16_to_f32(uint16_t h) {
    union { uint16_t u; half f; } v;
    v.u = h;
    return (float)v.f;
}

static inline uint16_t f32_to_fp16_bits(float f) {
    union { uint16_t u; half h; } v;
    v.h = (half)f;
    return v.u;
}

// ============================================================================
// Constant IQ Lookup Tables (in constant address space)
// ============================================================================
__attribute__((address_space(4))) static const uint8_t kmask_iq2xs[8] = {
    1, 2, 4, 8, 16, 32, 64, 128
};

__attribute__((address_space(4))) static const uint8_t ksigns_iq2xs[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255
};

__attribute__((address_space(4))) static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__attribute__((address_space(4))) static const uint32_t iq3xxs_grid[256] = {
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04
};

__attribute__((address_space(4))) static const uint32_t iq3s_grid[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101
};

// ============================================================================
// Block Structures (packed, matching GGML byte-for-byte)
// ============================================================================
typedef struct __attribute__((packed)) {
    uint16_t d;
    uint8_t qs[16];
} block_q4_0; // 18 B

typedef struct __attribute__((packed)) {
    uint16_t d;
    int8_t qs[32];
} block_q8_0; // 34 B

typedef struct __attribute__((packed)) {
    float d;
    int32_t sum_q;
    int8_t qs[32];
} block_q8_1_exact; // 40 B

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint8_t qh[4];
    uint8_t qs[16];
} block_q5_0; // 22 B

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
} block_q4_K; // 144 B

typedef struct __attribute__((packed)) {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
} block_q6_K; // 210 B

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint8_t qs[16];
} block_iq4_nl; // 18 B

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint8_t qs[96];
} block_iq3_xxs; // 98 B

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t signs[32];
    uint8_t scales[4];
} block_iq3_s; // 110 B

// ============================================================================
// 1. Wave64 GEMV Kernels: y[out] = W[out, in] * x[in]
//    Grid: (ceil(out / 4), 1, 1), Block: (256, 1, 1) -> 1 Wave64 per output row!
// ============================================================================

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void gemv_f32(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
              uint32_t out_dim, uint32_t in_dim) {
    uint32_t lane = __builtin_amdgcn_workitem_id_x() & 63;
    uint32_t sub_id = lane >> 4;
    uint32_t sub_lane = lane & 15;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 4 + sub_id;
    if (row >= out_dim) return;

    const float* w_row = W + (uint64_t)row * in_dim;
    const float4* w4 = (const float4*)w_row;
    const float4* x4 = (const float4*)x;
    uint32_t n4 = in_dim >> 2;
    float sum = 0.0f;
    for (uint32_t i = sub_lane; i < n4; i += 16) {
        float4 wv = w4[i];
        float4 xv = x4[i];
        sum += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    for (uint32_t i = (n4 << 2) + sub_lane; i < in_dim; i += 16) {
        sum += w_row[i] * x[i];
    }
    sum = subwave16_sum(sum);
    if (sub_lane == 0) y[row] = sum;
}

static inline void gemv_q8_0_row(const block_q8_0* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                 uint32_t row, uint32_t sub_lane, uint32_t in_dim) {
    uint32_t nb = in_dim >> 5;
    const block_q8_0* w_row = W + (uint64_t)row * nb;
    float sum = 0.0f;
    for (uint32_t b = sub_lane; b < nb; b += 8) {
        float d = fp16_to_f32(w_row[b].d);
        const float4* x4 = (const float4*)(x + (b << 5));
        float bsum = 0.0f;
        for (int j = 0; j < 8; j++) {
            uint32_t qw;
            __builtin_memcpy(&qw, w_row[b].qs + j * 4, 4);
            float4 xv = x4[j];
            bsum += (float)(int8_t)(qw & 0xFF) * xv.x
                  + (float)(int8_t)((qw >> 8) & 0xFF) * xv.y
                  + (float)(int8_t)((qw >> 16) & 0xFF) * xv.z
                  + (float)(int8_t)(qw >> 24) * xv.w;
        }
        sum += d * bsum;
    }
    sum = subwave8_sum(sum);
    if (sub_lane == 0) y[row] = sum;
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_q8_0(const block_q8_0* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
               uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;
    uint32_t sub_id = lane >> 3;
    uint32_t sub_lane = lane & 7;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32 + warp * 8 + sub_id;
    if (row >= out_dim) return;
    gemv_q8_0_row(W, x, y, row, sub_lane, in_dim);
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_q8_0_gate_sink(const block_q8_0* __restrict__ Wg, const block_q8_0* __restrict__ Ws,
                         const float* __restrict__ x, float* __restrict__ yg, float* __restrict__ ys,
                         uint32_t g_dim, uint32_t s_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;
    uint32_t sub_id = lane >> 3;
    uint32_t sub_lane = lane & 7;
    uint32_t grow = __builtin_amdgcn_workgroup_id_x() * 32 + warp * 8 + sub_id;
    if (grow < g_dim) {
        gemv_q8_0_row(Wg, x, yg, grow, sub_lane, in_dim);
    } else if (grow < g_dim + s_dim) {
        gemv_q8_0_row(Ws, x, ys, grow - g_dim, sub_lane, in_dim);
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_q5_0(const block_q5_0* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
               uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * WARPS_PER_BLOCK + warp;
    if (row >= out_dim) return;

    uint32_t nb = in_dim >> 5;
    const block_q5_0* w_row = W + (uint64_t)row * nb;
    float sum = 0.0f;
    for (uint32_t b = lane; b < nb; b += 64) {
        float d = fp16_to_f32(w_row[b].d);
        uint32_t qh;
        __builtin_memcpy(&qh, w_row[b].qh, 4);
        const float4* x4 = (const float4*)(x + (b << 5));
        float bsum = 0.0f;
        for (int j = 0; j < 4; j++) {
            uint32_t qw;
            __builtin_memcpy(&qw, w_row[b].qs + j * 4, 4);
            float4 xv0 = x4[j];
            float4 xv1 = x4[j + 4];
            uint32_t j4 = j * 4;
            bsum += (float)((int)((qw & 0x0F) | (((qh >> (j4 + 0)) & 1) << 4)) - 16) * xv0.x;
            bsum += (float)((int)(((qw >> 8) & 0x0F) | (((qh >> (j4 + 1)) & 1) << 4)) - 16) * xv0.y;
            bsum += (float)((int)(((qw >> 16) & 0x0F) | (((qh >> (j4 + 2)) & 1) << 4)) - 16) * xv0.z;
            bsum += (float)((int)(((qw >> 24) & 0x0F) | (((qh >> (j4 + 3)) & 1) << 4)) - 16) * xv0.w;
            bsum += (float)((int)(((qw >> 4) & 0x0F) | (((qh >> (j4 + 16)) & 1) << 4)) - 16) * xv1.x;
            bsum += (float)((int)(((qw >> 12) & 0x0F) | (((qh >> (j4 + 17)) & 1) << 4)) - 16) * xv1.y;
            bsum += (float)((int)(((qw >> 20) & 0x0F) | (((qh >> (j4 + 18)) & 1) << 4)) - 16) * xv1.z;
            bsum += (float)((int)((qw >> 28) | (((qh >> (j4 + 19)) & 1) << 4)) - 16) * xv1.w;
        }
        sum += d * bsum;
    }
    sum = wave64_sum(sum);
    if (lane == 0) y[row] = sum;
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_iq4_nl(const block_iq4_nl* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                 uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * WARPS_PER_BLOCK + warp;
    if (row >= out_dim) return;

    uint32_t nb = in_dim >> 5;
    const block_iq4_nl* w_row = W + (uint64_t)row * nb;
    float sum = 0.0f;
    for (uint32_t b = lane; b < nb; b += 64) {
        float d = fp16_to_f32(w_row[b].d);
        const float4* x4 = (const float4*)(x + (b << 5));
        float bsum = 0.0f;
        for (int j = 0; j < 4; j++) {
            uint32_t qw;
            __builtin_memcpy(&qw, w_row[b].qs + j * 4, 4);
            float4 xv0 = x4[j];
            float4 xv1 = x4[j + 4];
            bsum += (float)kvalues_iq4nl[qw & 0x0F] * xv0.x
                  + (float)kvalues_iq4nl[(qw >> 8) & 0x0F] * xv0.y
                  + (float)kvalues_iq4nl[(qw >> 16) & 0x0F] * xv0.z
                  + (float)kvalues_iq4nl[(qw >> 24) & 0x0F] * xv0.w
                  + (float)kvalues_iq4nl[(qw >> 4) & 0x0F] * xv1.x
                  + (float)kvalues_iq4nl[(qw >> 12) & 0x0F] * xv1.y
                  + (float)kvalues_iq4nl[(qw >> 20) & 0x0F] * xv1.z
                  + (float)kvalues_iq4nl[qw >> 28] * xv1.w;
        }
        sum += d * bsum;
    }
    sum = wave64_sum(sum);
    if (lane == 0) y[row] = sum;
}

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

static inline void gemv_q4_k_row(const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                 uint32_t row, uint32_t out_dim, uint32_t sub_lane, uint32_t in_dim) {
    uint32_t nb = in_dim >> 8;
    uint64_t total_blocks = (uint64_t)out_dim * nb;
    const uint8_t* qp_row = W + ((uint64_t)row * nb) * 128;
    const uint8_t* mp_row = W + total_blocks * 128 + ((uint64_t)row * nb) * 16;
    uint32_t total_sub = nb << 3;
    float sum = 0.0f;
    for (uint32_t s = sub_lane; s < total_sub; s += 8) {
        uint32_t b = s >> 3;
        uint32_t is = s & 7;
        uint4 mv = *(const uint4*)(mp_row + (uint64_t)b * 16);
        float d = fp16_to_f32((uint16_t)(mv.x & 0xFFFFu));
        float dmin = fp16_to_f32((uint16_t)(mv.x >> 16));
        const uint8_t* scales = (const uint8_t*)&mv + 4;
        uint8_t sc, m;
        get_scale_min_k4((int)is, scales, &sc, &m);
        float ds = d * (float)sc;
        float dm = dmin * (float)m;

        uint32_t chunk = is >> 1;
        uint32_t sub = is & 1;
        const uint4* q4 = (const uint4*)(qp_row + (uint64_t)b * 128 + chunk * 32);
        uint4 qv0 = q4[0];
        uint4 qv1 = q4[1];
        uint32_t qws[8] = { qv0.x, qv0.y, qv0.z, qv0.w, qv1.x, qv1.y, qv1.z, qv1.w };
        const float4* x4 = (const float4*)(x + (b << 8) + is * 32);
        float s_q = 0.0f;
        float s_x = 0.0f;
        uint32_t shift = sub * 4;
        for (int l = 0; l < 8; l++) {
            uint32_t qw = qws[l] >> shift;
            float4 xv = x4[l];
            s_q += (float)(qw & 0xF) * xv.x
                 + (float)((qw >> 8) & 0xF) * xv.y
                 + (float)((qw >> 16) & 0xF) * xv.z
                 + (float)((qw >> 24) & 0xF) * xv.w;
            s_x += xv.x + xv.y + xv.z + xv.w;
        }
        sum += ds * s_q - dm * s_x;
    }
    sum = subwave8_sum(sum);
    if (sub_lane == 0) y[row] = sum;
}

static inline void q8_1_store_sub32(float val, uint32_t tid, block_q8_1_exact* blk) {
    uint32_t lane32 = tid & 31;
    float av = val < 0.0f ? -val : val;
    float max_v = av;
    max_v = DPP_MAX_F32(max_v, 0xB1);
    max_v = DPP_MAX_F32(max_v, 0x4E);
    max_v = DPP_MAX_F32(max_v, 0x104);
    max_v = DPP_MAX_F32(max_v, 0x108);
    union { float f; int i; } u, p;
    u.f = max_v;
    p.i = __builtin_amdgcn_permlanex16(u.i, u.i, 0, 0, 0, 0);
    max_v = p.f > max_v ? p.f : max_v;
    u.f = max_v;
    int r0 = __builtin_amdgcn_readlane(u.i, 0);
    int r32 = __builtin_amdgcn_readlane(u.i, 32);
    u.i = (tid & 32) ? r32 : r0;
    max_v = u.f;

    float d = max_v / 127.0f;
    float id = d > 0.0f ? 127.0f / max_v : 0.0f;
    int q = (int)__builtin_rintf(val * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    blk->qs[lane32] = (int8_t)q;

    int qsum = q;
    qsum += __builtin_amdgcn_update_dpp(0, qsum, 0xB1, 0xf, 0xf, 1);
    qsum += __builtin_amdgcn_update_dpp(0, qsum, 0x4E, 0xf, 0xf, 1);
    qsum += __builtin_amdgcn_update_dpp(0, qsum, 0x104, 0xf, 0xf, 1);
    qsum += __builtin_amdgcn_update_dpp(0, qsum, 0x108, 0xf, 0xf, 1);
    qsum += __builtin_amdgcn_permlanex16(qsum, qsum, 0, 0, 0, 0);
    if (lane32 == 0) {
        blk->d = d;
        blk->sum_q = qsum;
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void quantize_q8_1_f32(const float* __restrict__ x, block_q8_1_exact* __restrict__ y, uint32_t n) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t lane = tid & 31;
    uint32_t blk = __builtin_amdgcn_workgroup_id_x() * 8 + (tid >> 5);
    uint32_t idx = blk * 32 + lane;
    if (idx >= n) return;
    q8_1_store_sub32(x[idx], tid, &y[blk]);
}

static inline void gemv_q4_k_q8_1_row(const uint8_t* __restrict__ W, const block_q8_1_exact* __restrict__ x_q8,
                                      float* __restrict__ y, uint32_t row, uint32_t out_dim, uint32_t sub_lane, uint32_t in_dim) {
    uint32_t nb = in_dim >> 8;
    uint64_t total_blocks = (uint64_t)out_dim * nb;
    const uint8_t* qp_row = W + ((uint64_t)row * nb) * 128;
    const uint8_t* mp_row = W + total_blocks * 128 + ((uint64_t)row * nb) * 16;
    uint32_t total_sub = nb << 3;
    float sum = 0.0f;
    for (uint32_t s = sub_lane; s < total_sub; s += 8) {
        uint32_t b = s >> 3;
        uint32_t is = s & 7;
        uint4 mv = *(const uint4*)(mp_row + (uint64_t)b * 16);
        float d = fp16_to_f32((uint16_t)(mv.x & 0xFFFFu));
        float dmin = fp16_to_f32((uint16_t)(mv.x >> 16));
        const uint8_t* scales = (const uint8_t*)&mv + 4;
        uint8_t sc, m;
        get_scale_min_k4((int)is, scales, &sc, &m);
        float ds = d * (float)sc;
        float dm = dmin * (float)m;

        uint32_t chunk = is >> 1;
        uint32_t sub = is & 1;
        const uint4* q4 = (const uint4*)(qp_row + (uint64_t)b * 128 + chunk * 32);
        uint4 qv0 = q4[0];
        uint4 qv1 = q4[1];
        const block_q8_1_exact* xb = x_q8 + (b << 3) + is;
        const int32_t* x4 = (const int32_t*)xb->qs;
        int32_t acc_q = 0;
        uint32_t shift = sub * 4;
        acc_q = __builtin_amdgcn_sudot4(0, (int32_t)((qv0.x >> shift) & 0x0F0F0F0Fu), 1, x4[0], acc_q, 0);
        acc_q = __builtin_amdgcn_sudot4(0, (int32_t)((qv0.y >> shift) & 0x0F0F0F0Fu), 1, x4[1], acc_q, 0);
        acc_q = __builtin_amdgcn_sudot4(0, (int32_t)((qv0.z >> shift) & 0x0F0F0F0Fu), 1, x4[2], acc_q, 0);
        acc_q = __builtin_amdgcn_sudot4(0, (int32_t)((qv0.w >> shift) & 0x0F0F0F0Fu), 1, x4[3], acc_q, 0);
        acc_q = __builtin_amdgcn_sudot4(0, (int32_t)((qv1.x >> shift) & 0x0F0F0F0Fu), 1, x4[4], acc_q, 0);
        acc_q = __builtin_amdgcn_sudot4(0, (int32_t)((qv1.y >> shift) & 0x0F0F0F0Fu), 1, x4[5], acc_q, 0);
        acc_q = __builtin_amdgcn_sudot4(0, (int32_t)((qv1.z >> shift) & 0x0F0F0F0Fu), 1, x4[6], acc_q, 0);
        acc_q = __builtin_amdgcn_sudot4(0, (int32_t)((qv1.w >> shift) & 0x0F0F0F0Fu), 1, x4[7], acc_q, 0);
        sum += xb->d * (ds * (float)acc_q - dm * (float)xb->sum_q);
    }
    sum = subwave8_sum(sum);
    if (sub_lane == 0) y[row] = sum;
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_q4_k_q8_1_sudot4(const uint8_t* __restrict__ W, const block_q8_1_exact* __restrict__ x_q8,
                           float* __restrict__ y, uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    if (row >= out_dim) return;
    gemv_q4_k_q8_1_row(W, x_q8, y, row, out_dim, sub_lane, in_dim);
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_q4_k_qkvr_q8_1(const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Wk,
                         const uint8_t* __restrict__ Wv, const uint8_t* __restrict__ Wr,
                         const block_q8_1_exact* __restrict__ xq, const block_q8_1_exact* __restrict__ xk, const block_q8_1_exact* __restrict__ xv,
                         float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv, float* __restrict__ yr,
                         uint32_t q_dim, uint32_t kv_dim, uint32_t r_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t grow = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    if (grow < q_dim) {
        gemv_q4_k_q8_1_row(Wq, xq, yq, grow, q_dim, sub_lane, in_dim);
    } else if (grow < q_dim + kv_dim) {
        gemv_q4_k_q8_1_row(Wk, xk, yk, grow - q_dim, kv_dim, sub_lane, in_dim);
    } else if (grow < q_dim + 2 * kv_dim) {
        gemv_q4_k_q8_1_row(Wv, xv, yv, grow - q_dim - kv_dim, kv_dim, sub_lane, in_dim);
    } else if (grow < q_dim + 2 * kv_dim + r_dim) {
        gemv_q4_k_q8_1_row(Wr, xq, yr, grow - q_dim - 2 * kv_dim, r_dim, sub_lane, in_dim);
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_q4_k(const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
               uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    if (row >= out_dim) return;
    gemv_q4_k_row(W, x, y, row, out_dim, sub_lane, in_dim);
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_q4_k_qkvr(const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Wk,
                    const uint8_t* __restrict__ Wv, const uint8_t* __restrict__ Wr,
                    const float* __restrict__ xq, const float* __restrict__ xk, const float* __restrict__ xv,
                    float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv, float* __restrict__ yr,
                    uint32_t q_dim, uint32_t kv_dim, uint32_t r_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t grow = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    if (grow < q_dim) {
        gemv_q4_k_row(Wq, xq, yq, grow, q_dim, sub_lane, in_dim);
    } else if (grow < q_dim + kv_dim) {
        gemv_q4_k_row(Wk, xk, yk, grow - q_dim, kv_dim, sub_lane, in_dim);
    } else if (grow < q_dim + 2 * kv_dim) {
        gemv_q4_k_row(Wv, xv, yv, grow - q_dim - kv_dim, kv_dim, sub_lane, in_dim);
    } else if (grow < q_dim + 2 * kv_dim + r_dim) {
        gemv_q4_k_row(Wr, xq, yr, grow - q_dim - 2 * kv_dim, r_dim, sub_lane, in_dim);
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_q6_k(const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
               uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    if (row >= out_dim) return;

    uint32_t nb = in_dim >> 8;
    uint64_t total_blocks = (uint64_t)out_dim * nb;
    const uint8_t* qp_row = W + ((uint64_t)row * nb) * 208;
    const uint16_t* dp_row = (const uint16_t*)(W + total_blocks * 208) + (uint64_t)row * nb;
    uint32_t total_sub = nb << 3;
    float sum = 0.0f;
    for (uint32_t s = sub_lane; s < total_sub; s += 8) {
        uint32_t b = s >> 3;
        uint32_t sub = s & 7;
        uint32_t half_idx = sub >> 2;
        uint32_t qtr = sub & 3;
        float d = fp16_to_f32(dp_row[b]);
        const uint8_t* qp = qp_row + (uint64_t)b * 208;
        const uint8_t* ql = qp + half_idx * 64 + ((qtr & 1) * 32);
        const uint8_t* qh = qp + 128 + half_idx * 32;
        const int8_t* sc = (const int8_t*)(qp + 192 + half_idx * 8 + qtr * 2);
        const float* xb = x + (b << 8) + sub * 32;
        uint32_t shift_qh = qtr * 2;
        uint32_t shift_ql = (qtr >> 1) * 4;

        float bsum0 = 0.0f, bsum1 = 0.0f;
        for (int l = 0; l < 16; l++) {
            int8_t q0 = (int8_t)(((ql[l] >> shift_ql) & 0xF) | (((qh[l] >> shift_qh) & 3) << 4)) - 32;
            bsum0 += (float)q0 * xb[l];
        }
        for (int l = 16; l < 32; l++) {
            int8_t q1 = (int8_t)(((ql[l] >> shift_ql) & 0xF) | (((qh[l] >> shift_qh) & 3) << 4)) - 32;
            bsum1 += (float)q1 * xb[l];
        }
        sum += d * ((float)sc[0] * bsum0 + (float)sc[1] * bsum1);
    }
    sum = subwave8_sum(sum);
    if (sub_lane == 0) y[row] = sum;
}

static inline float dot_iq3_s_sub32(const block_iq3_s* b, uint32_t ib32, const float* xb) {
    float d = fp16_to_f32(b->d);
    uint8_t sc_byte = b->scales[ib32 >> 1];
    float db = d * (float)(1 + 2 * ((ib32 & 1) ? (sc_byte >> 4) : (sc_byte & 0xF)));
    const uint8_t* qs = b->qs + ib32 * 8;
    const uint8_t qh = b->qh[ib32];
    const uint8_t* signs = b->signs + ib32 * 4;
    float s = 0.0f;
    for (int l = 0; l < 4; l++) {
        uint32_t g1 = iq3s_grid[qs[2*l+0] | (((uint32_t)qh << (8 - 2*l)) & 256)];
        uint32_t g2 = iq3s_grid[qs[2*l+1] | (((uint32_t)qh << (7 - 2*l)) & 256)];
        uint8_t sg = signs[l];
        for (int j = 0; j < 4; j++) {
            float w1 = (float)((g1 >> (8*j)) & 0xFF) * ((sg & kmask_iq2xs[j+0]) ? -1.0f : 1.0f);
            float w2 = (float)((g2 >> (8*j)) & 0xFF) * ((sg & kmask_iq2xs[j+4]) ? -1.0f : 1.0f);
            s += w1 * xb[j + 0] + w2 * xb[j + 4];
        }
        xb += 8;
    }
    return db * s;
}

static inline float dot_iq3_xxs_sub32(const block_iq3_xxs* b, uint32_t ib32, const float* xb) {
    float d = fp16_to_f32(b->d);
    const uint8_t* qs = b->qs + ib32 * 8;
    const uint8_t* ss = b->qs + 64 + ib32 * 4;
    uint32_t aux32 = (uint32_t)ss[0] | ((uint32_t)ss[1] << 8) | ((uint32_t)ss[2] << 16) | ((uint32_t)ss[3] << 24);
    float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
    float s = 0.0f;
    for (int l = 0; l < 4; l++) {
        uint8_t sg = ksigns_iq2xs[(aux32 >> (7*l)) & 127];
        uint32_t g1 = iq3xxs_grid[qs[2*l+0]];
        uint32_t g2 = iq3xxs_grid[qs[2*l+1]];
        for (int j = 0; j < 4; j++) {
            float w1 = (float)((g1 >> (8*j)) & 0xFF) * ((sg & kmask_iq2xs[j+0]) ? -1.0f : 1.0f);
            float w2 = (float)((g2 >> (8*j)) & 0xFF) * ((sg & kmask_iq2xs[j+4]) ? -1.0f : 1.0f);
            s += w1 * xb[j + 0] + w2 * xb[j + 4];
        }
        xb += 8;
    }
    return db * s;
}

// MoE Indexed GEMV kernels:
// Grid: (ceil(out_dim / 4), top_k, 1), Block: (256, 1, 1)
// y_out[k * out_dim + row] = W[expert_ids[k], row, :] * x (or x_per_k[k * in_dim + :])
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_gemv_iq3_s(const uint8_t* __restrict__ W, const float* __restrict__ x,
                    const int32_t* __restrict__ expert_ids, float* __restrict__ y,
                    uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    uint32_t k_idx = __builtin_amdgcn_workgroup_id_y();
    if (row >= out_dim) return;

    int32_t exp_id = expert_ids[k_idx];
    uint32_t nb = in_dim >> 8;
    uint64_t blk_base = ((uint64_t)exp_id * out_dim + row) * nb;
    const uint8_t* q_base = W + blk_base * 96;
    const uint8_t* m_base = W + ((uint64_t)128 * out_dim * nb) * 96 + blk_base * 14;
    uint32_t total_sub = nb << 3;
    float sum = 0.0f;
    for (uint32_t s = sub_lane; s < total_sub; s += 8) {
        uint32_t b = s >> 3;
        uint32_t ib32 = s & 7;
        const uint8_t* qp = q_base + (uint64_t)b * 96;
        const uint8_t* mp = m_base + (uint64_t)b * 14;
        uint16_t d_u16;
        __builtin_memcpy(&d_u16, mp, 2);
        float d = fp16_to_f32(d_u16);
        uint8_t sc_byte = mp[10 + (ib32 >> 1)];
        float db = d * (float)(1 + 2 * ((ib32 & 1) ? (sc_byte >> 4) : (sc_byte & 0xF)));
        const uint8_t* qs = qp + ib32 * 8;
        const uint8_t qh = mp[2 + ib32];
        const uint8_t* signs = qp + 64 + ib32 * 4;
        const float* xb = x + (s << 5);
        float s_val = 0.0f;
        for (int l = 0; l < 4; l++) {
            uint32_t g1 = iq3s_grid[qs[2*l+0] | (((uint32_t)qh << (8 - 2*l)) & 256)];
            uint32_t g2 = iq3s_grid[qs[2*l+1] | (((uint32_t)qh << (7 - 2*l)) & 256)];
            uint8_t sg = signs[l];
            for (int j = 0; j < 4; j++) {
                float w1 = (float)((g1 >> (8*j)) & 0xFF) * ((sg & kmask_iq2xs[j+0]) ? -1.0f : 1.0f);
                float w2 = (float)((g2 >> (8*j)) & 0xFF) * ((sg & kmask_iq2xs[j+4]) ? -1.0f : 1.0f);
                s_val += w1 * xb[j + 0] + w2 * xb[j + 4];
            }
            xb += 8;
        }
        sum += db * s_val;
    }
    sum = subwave8_sum(sum);
    if (sub_lane == 0) y[k_idx * out_dim + row] = sum;
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_gemv_iq3_xxs(const uint8_t* __restrict__ W, const float* __restrict__ x,
                      const int32_t* __restrict__ expert_ids, float* __restrict__ y,
                      uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    uint32_t k_idx = __builtin_amdgcn_workgroup_id_y();
    if (row >= out_dim) return;

    int32_t exp_id = expert_ids[k_idx];
    uint32_t nb = in_dim >> 8;
    uint64_t blk_base = ((uint64_t)exp_id * out_dim + row) * nb;
    const uint8_t* q_base = W + blk_base * 96;
    const uint16_t* d_base = (const uint16_t*)(W + ((uint64_t)128 * out_dim * nb) * 96) + blk_base;
    uint32_t total_sub = nb << 3;
    float sum = 0.0f;
    for (uint32_t s = sub_lane; s < total_sub; s += 8) {
        uint32_t b = s >> 3;
        uint32_t ib32 = s & 7;
        float d = fp16_to_f32(d_base[b]);
        const uint8_t* qp = q_base + (uint64_t)b * 96;
        const uint8_t* qs = qp + ib32 * 8;
        const uint8_t* ss = qp + 64 + ib32 * 4;
        uint32_t aux32 = (uint32_t)ss[0] | ((uint32_t)ss[1] << 8) | ((uint32_t)ss[2] << 16) | ((uint32_t)ss[3] << 24);
        float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        const float* xb = x + (s << 5);
        float s_val = 0.0f;
        for (int l = 0; l < 4; l++) {
            uint8_t sg = ksigns_iq2xs[(aux32 >> (7*l)) & 127];
            uint32_t g1 = iq3xxs_grid[qs[2*l+0]];
            uint32_t g2 = iq3xxs_grid[qs[2*l+1]];
            for (int j = 0; j < 4; j++) {
                float w1 = (float)((g1 >> (8*j)) & 0xFF) * ((sg & kmask_iq2xs[j+0]) ? -1.0f : 1.0f);
                float w2 = (float)((g2 >> (8*j)) & 0xFF) * ((sg & kmask_iq2xs[j+4]) ? -1.0f : 1.0f);
                s_val += w1 * xb[j + 0] + w2 * xb[j + 4];
            }
            xb += 8;
        }
        sum += db * s_val;
    }
    sum = subwave8_sum(sum);
    if (sub_lane == 0) y[k_idx * out_dim + row] = sum;
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_gemv_q5_0(const uint8_t* __restrict__ W, const float* __restrict__ x_per_k,
                   const int32_t* __restrict__ expert_ids, float* __restrict__ y,
                   uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;
    uint32_t sub_id = lane >> 2;
    uint32_t sub_lane = lane & 3;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 64 + warp * 16 + sub_id;
    uint32_t k_idx = __builtin_amdgcn_workgroup_id_y();
    if (row >= out_dim) return;

    int32_t exp_id = expert_ids[k_idx];
    uint32_t nb = in_dim >> 5;
    uint64_t blk_base = ((uint64_t)exp_id * out_dim + row) * nb;
    const uint4* q_base = (const uint4*)(W + blk_base * 16);
    const uint8_t* m_base = W + ((uint64_t)128 * out_dim * nb) * 16 + blk_base * 6;
    const float* x = x_per_k + k_idx * in_dim;
    float sum = 0.0f;
    for (uint32_t b = sub_lane; b < nb; b += 4) {
        const uint8_t* mp = m_base + (uint64_t)b * 6;
        uint16_t d_u16;
        __builtin_memcpy(&d_u16, mp, 2);
        float d = fp16_to_f32(d_u16);
        uint32_t qh;
        __builtin_memcpy(&qh, mp + 2, 4);
        uint4 qv = q_base[b];
        uint32_t qws[4] = { qv.x, qv.y, qv.z, qv.w };
        const float4* x4 = (const float4*)(x + (b << 5));
        float bsum = 0.0f;
        for (int j = 0; j < 4; j++) {
            uint32_t qw = qws[j];
            float4 xv0 = x4[j];
            float4 xv1 = x4[j + 4];
            uint32_t j4 = j * 4;
            bsum += (float)((int)((qw & 0x0F) | (((qh >> (j4 + 0)) & 1) << 4)) - 16) * xv0.x;
            bsum += (float)((int)(((qw >> 8) & 0x0F) | (((qh >> (j4 + 1)) & 1) << 4)) - 16) * xv0.y;
            bsum += (float)((int)(((qw >> 16) & 0x0F) | (((qh >> (j4 + 2)) & 1) << 4)) - 16) * xv0.z;
            bsum += (float)((int)(((qw >> 24) & 0x0F) | (((qh >> (j4 + 3)) & 1) << 4)) - 16) * xv0.w;
            bsum += (float)((int)(((qw >> 4) & 0x0F) | (((qh >> (j4 + 16)) & 1) << 4)) - 16) * xv1.x;
            bsum += (float)((int)(((qw >> 12) & 0x0F) | (((qh >> (j4 + 17)) & 1) << 4)) - 16) * xv1.y;
            bsum += (float)((int)(((qw >> 20) & 0x0F) | (((qh >> (j4 + 18)) & 1) << 4)) - 16) * xv1.z;
            bsum += (float)((int)((qw >> 28) | (((qh >> (j4 + 19)) & 1) << 4)) - 16) * xv1.w;
        }
        sum += d * bsum;
    }
    sum = subwave4_sum(sum);
    if (sub_lane == 0) y[k_idx * out_dim + row] = sum;
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_gemv_iq4_nl(const uint8_t* __restrict__ W, const float* __restrict__ x_per_k,
                     const int32_t* __restrict__ expert_ids, float* __restrict__ y,
                     uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;
    uint32_t sub_id = lane >> 2;
    uint32_t sub_lane = lane & 3;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 64 + warp * 16 + sub_id;
    uint32_t k_idx = __builtin_amdgcn_workgroup_id_y();
    if (row >= out_dim) return;

    int32_t exp_id = expert_ids[k_idx];
    uint32_t nb = in_dim >> 5;
    uint64_t blk_base = ((uint64_t)exp_id * out_dim + row) * nb;
    const uint4* q_base = (const uint4*)(W + blk_base * 16);
    const uint16_t* d_base = (const uint16_t*)(W + ((uint64_t)128 * out_dim * nb) * 16) + blk_base;
    const float* x = x_per_k + k_idx * in_dim;
    float sum = 0.0f;
    for (uint32_t b = sub_lane; b < nb; b += 4) {
        float d = fp16_to_f32(d_base[b]);
        uint4 qv = q_base[b];
        uint32_t qws[4] = { qv.x, qv.y, qv.z, qv.w };
        const float4* x4 = (const float4*)(x + (b << 5));
        float bsum = 0.0f;
        for (int j = 0; j < 4; j++) {
            uint32_t qw = qws[j];
            float4 xv0 = x4[j];
            float4 xv1 = x4[j + 4];
            bsum += (float)kvalues_iq4nl[qw & 0x0F] * xv0.x
                  + (float)kvalues_iq4nl[(qw >> 8) & 0x0F] * xv0.y
                  + (float)kvalues_iq4nl[(qw >> 16) & 0x0F] * xv0.z
                  + (float)kvalues_iq4nl[(qw >> 24) & 0x0F] * xv0.w
                  + (float)kvalues_iq4nl[(qw >> 4) & 0x0F] * xv1.x
                  + (float)kvalues_iq4nl[(qw >> 12) & 0x0F] * xv1.y
                  + (float)kvalues_iq4nl[(qw >> 20) & 0x0F] * xv1.z
                  + (float)kvalues_iq4nl[qw >> 28] * xv1.w;
        }
        sum += d * bsum;
    }
    sum = subwave4_sum(sum);
    if (sub_lane == 0) y[k_idx * out_dim + row] = sum;
}

// ============================================================================
// 2. Norms, Clip, Activations, ShortConv, Residual Mix, Router, Attention
// ============================================================================

static __attribute__((address_space(3), loader_uninitialized)) float lds_red[4];

// RMSNorm: y = x * rsqrt(mean(x^2) + eps) * w
// Grid: (n_rows, 1, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void rmsnorm_q8_1_f32(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                      block_q8_1_exact* __restrict__ y_q8, uint32_t dim, float eps) {
    uint32_t row = __builtin_amdgcn_workgroup_id_x();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;

    const float* xr = x + (uint64_t)row * dim;
    float* yr = y + (uint64_t)row * dim;
    block_q8_1_exact* yq = y_q8 + (uint64_t)row * (dim >> 5);

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        float v = xr[i];
        ss += v * v;
    }
    ss = wave64_sum(ss);
    if (lane == 0) lds_red[warp] = ss;
    LDS_BARRIER();
    if (tid == 0) {
        lds_red[0] = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
    }
    LDS_BARRIER();
    float scale = 1.0f / __builtin_sqrtf(lds_red[0] / (float)dim + eps);
    for (uint32_t i = tid; i < dim; i += 256) {
        float val = xr[i] * scale * (w ? w[i] : 1.0f);
        yr[i] = val;
        q8_1_store_sub32(val, tid, &yq[i >> 5]);
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void rmsnorm3_q8_1_f32(const float* __restrict__ x0, const float* __restrict__ w0, float* __restrict__ y0, block_q8_1_exact* __restrict__ yq0,
                       const float* __restrict__ x1, const float* __restrict__ w1, float* __restrict__ y1, block_q8_1_exact* __restrict__ yq1,
                       const float* __restrict__ x2, const float* __restrict__ w2, float* __restrict__ y2, block_q8_1_exact* __restrict__ yq2,
                       uint32_t dim, float eps) {
    uint32_t wg = __builtin_amdgcn_workgroup_id_x();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;

    const float* xr = (wg == 0) ? x0 : ((wg == 1) ? x1 : x2);
    const float* wr = (wg == 0) ? w0 : ((wg == 1) ? w1 : w2);
    float* yr = (wg == 0) ? y0 : ((wg == 1) ? y1 : y2);
    block_q8_1_exact* yq = (wg == 0) ? yq0 : ((wg == 1) ? yq1 : yq2);

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        float v = xr[i];
        ss += v * v;
    }
    ss = wave64_sum(ss);
    if (lane == 0) lds_red[warp] = ss;
    LDS_BARRIER();
    if (tid == 0) {
        lds_red[0] = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
    }
    LDS_BARRIER();
    float scale = 1.0f / __builtin_sqrtf(lds_red[0] / (float)dim + eps);
    for (uint32_t i = tid; i < dim; i += 256) {
        float val = xr[i] * scale * wr[i];
        yr[i] = val;
        q8_1_store_sub32(val, tid, &yq[i >> 5]);
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                 uint32_t dim, float eps) {
    uint32_t row = __builtin_amdgcn_workgroup_id_x();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;

    const float* xr = x + (uint64_t)row * dim;
    float* yr = y + (uint64_t)row * dim;

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        float v = xr[i];
        ss += v * v;
    }
    ss = wave64_sum(ss);
    if (lane == 0) lds_red[warp] = ss;
    LDS_BARRIER();
    if (tid == 0) {
        lds_red[0] = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
    }
    LDS_BARRIER();
    float scale = 1.0f / __builtin_sqrtf(lds_red[0] / (float)dim + eps);
    if (w) {
        for (uint32_t i = tid; i < dim; i += 256) {
            yr[i] = xr[i] * scale * w[i];
        }
    } else {
        for (uint32_t i = tid; i < dim; i += 256) {
            yr[i] = xr[i] * scale;
        }
    }
}

// Fused 3-way RMSNorm: Grid (3, 1, 1), Block (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void rmsnorm3_f32(const float* __restrict__ x0, const float* __restrict__ w0, float* __restrict__ y0,
                  const float* __restrict__ x1, const float* __restrict__ w1, float* __restrict__ y1,
                  const float* __restrict__ x2, const float* __restrict__ w2, float* __restrict__ y2,
                  uint32_t dim, float eps) {
    uint32_t wg = __builtin_amdgcn_workgroup_id_x();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;

    const float* xr = (wg == 0) ? x0 : ((wg == 1) ? x1 : x2);
    const float* wr = (wg == 0) ? w0 : ((wg == 1) ? w1 : w2);
    float* yr = (wg == 0) ? y0 : ((wg == 1) ? y1 : y2);

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        float v = xr[i];
        ss += v * v;
    }
    ss = wave64_sum(ss);
    if (lane == 0) lds_red[warp] = ss;
    LDS_BARRIER();
    if (tid == 0) {
        lds_red[0] = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
    }
    LDS_BARRIER();
    float scale = 1.0f / __builtin_sqrtf(lds_red[0] / (float)dim + eps);
    for (uint32_t i = tid; i < dim; i += 256) {
        yr[i] = xr[i] * scale * wr[i];
    }
}

// Batched 3-way RMSNorm for M <= 4: Grid (3, M, 1), Block (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void rmsnorm3_m4_f32(const float* __restrict__ x0, const float* __restrict__ w0, float* __restrict__ y0,
                     const float* __restrict__ x1, const float* __restrict__ w1, float* __restrict__ y1,
                     const float* __restrict__ x2, const float* __restrict__ w2, float* __restrict__ y2,
                     uint32_t dim, float eps) {
    uint32_t wg = __builtin_amdgcn_workgroup_id_x();
    uint32_t t = __builtin_amdgcn_workgroup_id_y();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;

    uint64_t off = (uint64_t)t * dim;
    const float* xr = ((wg == 0) ? x0 : ((wg == 1) ? x1 : x2)) + off;
    const float* wr = (wg == 0) ? w0 : ((wg == 1) ? w1 : w2);
    float* yr = ((wg == 0) ? y0 : ((wg == 1) ? y1 : y2)) + off;

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        float v = xr[i];
        ss += v * v;
    }
    ss = wave64_sum(ss);
    if (lane == 0) lds_red[warp] = ss;
    LDS_BARRIER();
    if (tid == 0) {
        lds_red[0] = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
    }
    LDS_BARRIER();
    float scale = 1.0f / __builtin_sqrtf(lds_red[0] / (float)dim + eps);
    for (uint32_t i = tid; i < dim; i += 256) {
        yr[i] = xr[i] * scale * wr[i];
    }
}

// Batched 3-way RMSNorm + Q8_1 quantization for M <= 8: Grid (3, M, 1), Block (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void rmsnorm3_q8_1_m8_f32(const float* __restrict__ x0, const float* __restrict__ w0, float* __restrict__ y0, block_q8_1_exact* __restrict__ yq0,
                          const float* __restrict__ x1, const float* __restrict__ w1, float* __restrict__ y1, block_q8_1_exact* __restrict__ yq1,
                          const float* __restrict__ x2, const float* __restrict__ w2, float* __restrict__ y2, block_q8_1_exact* __restrict__ yq2,
                          uint32_t dim, float eps) {
    uint32_t wg = __builtin_amdgcn_workgroup_id_x();
    uint32_t t = __builtin_amdgcn_workgroup_id_y();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;

    uint64_t off = (uint64_t)t * dim;
    uint64_t qoff = (uint64_t)t * (dim >> 5);
    const float* xr = ((wg == 0) ? x0 : ((wg == 1) ? x1 : x2)) + off;
    const float* wr = (wg == 0) ? w0 : ((wg == 1) ? w1 : w2);
    float* yr = ((wg == 0) ? y0 : ((wg == 1) ? y1 : y2)) + off;
    block_q8_1_exact* yq = ((wg == 0) ? yq0 : ((wg == 1) ? yq1 : yq2)) + qoff;

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        float v = xr[i];
        ss += v * v;
    }
    ss = wave64_sum(ss);
    if (lane == 0) lds_red[warp] = ss;
    LDS_BARRIER();
    if (tid == 0) {
        lds_red[0] = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
    }
    LDS_BARRIER();
    float scale = 1.0f / __builtin_sqrtf(lds_red[0] / (float)dim + eps);
    for (uint32_t i = tid; i < dim; i += 256) {
        float val = xr[i] * scale * wr[i];
        yr[i] = val;
        q8_1_store_sub32(val, tid, &yq[i >> 5]);
    }
}

// Clip: optional per-element scale, then L2-norm clamp per row of `dim`
// Grid: (n_rows, 1, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void clip_l2_f32(float* __restrict__ x, const float* __restrict__ scale_vec,
                 uint32_t dim, float threshold, const float* __restrict__ tau_ptr) {
    uint32_t row = __builtin_amdgcn_workgroup_id_x();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;

    float* xr = x + (uint64_t)row * dim;
    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        float v = xr[i];
        if (scale_vec) v *= scale_vec[row * dim + i];
        xr[i] = v;
        ss += v * v;
    }
    ss = wave64_sum(ss);
    if (lane == 0) lds_red[warp] = ss;
    LDS_BARRIER();
    if (tid == 0) {
        lds_red[0] = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
    }
    LDS_BARRIER();
    float norm = __builtin_sqrtf(lds_red[0]);
    float tau_mul = tau_ptr ? *tau_ptr : 1.0f;
    float factor = (norm > threshold ? (threshold / norm) : 1.0f) * tau_mul;
    for (uint32_t i = tid; i < dim; i += 256) {
        xr[i] *= factor;
    }
}

// Block Attention Residuals / Loop Message Mix:
// Given `n_states` normalized state vectors in `states[0..n_states-1]` (each of length `dim`),
// and `n_queries` query vectors `queries[0..n_queries-1]` (each of length `dim`):
// scores[q, s] = dot(states[s], queries[q]) / sqrt(dim)
// probs[q, s]  = softmax_s(scores[q, s])
// out[q, d]    = sum_s probs[q, s] * states[s, d]
// Grid: (n_queries, 1, 1), Block: (256, 1, 1)
static __attribute__((address_space(3), loader_uninitialized)) float lds_probs[32];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void mix_attn_f32(const float* __restrict__ states, const float* __restrict__ queries,
                  float* __restrict__ out, uint32_t n_states, uint32_t dim) {
    uint32_t q_idx = __builtin_amdgcn_workgroup_id_x();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;

    const float* q = queries + (uint64_t)q_idx * dim;
    float inv_sqrt_d = 1.0f / __builtin_sqrtf((float)dim);

    float max_score = -1e30f;
    for (uint32_t s = 0; s < n_states; s++) {
        const float* st = states + (uint64_t)s * dim;
        float dot = 0.0f;
        for (uint32_t i = tid; i < dim; i += 256) {
            dot += st[i] * q[i];
        }
        dot = wave64_sum(dot);
        if (lane == 0) lds_red[warp] = dot;
        LDS_BARRIER();
        if (tid == 0) {
            float sc = (lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3]) * inv_sqrt_d;
            lds_probs[s] = sc;
        }
        LDS_BARRIER();
        if (lds_probs[s] > max_score) max_score = lds_probs[s];
    }

    if (tid == 0) {
        float sum_exp = 0.0f;
        for (uint32_t s = 0; s < n_states; s++) {
            float e = __builtin_expf(lds_probs[s] - max_score);
            lds_probs[s] = e;
            sum_exp += e;
        }
        float inv_sum = 1.0f / sum_exp;
        for (uint32_t s = 0; s < n_states; s++) {
            lds_probs[s] *= inv_sum;
        }
    }
    LDS_BARRIER();

    float* o = out + (uint64_t)q_idx * dim;
    for (uint32_t i = tid; i < dim; i += 256) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < n_states; s++) {
            acc += lds_probs[s] * states[(uint64_t)s * dim + i];
        }
        o[i] = acc;
    }
}

// Fused Mix: normalizes `cur` on the fly, mixes with pre-normalized `b0..b3`
// Grid: (n_queries, 1, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void mix_attn_fused_f32(const float* __restrict__ cur,
                        const float* __restrict__ b0,
                        const float* __restrict__ b1,
                        const float* __restrict__ b2,
                        const float* __restrict__ b3,
                        uint32_t n_blocks,
                        const float* __restrict__ queries,
                        float* __restrict__ out,
                        uint32_t dim, float eps) {
    uint32_t q_idx = __builtin_amdgcn_workgroup_id_x();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;

    // 1. Compute rms_scale of `cur`
    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        float v = cur[i];
        ss += v * v;
    }
    ss = wave64_sum(ss);
    if (lane == 0) lds_red[warp] = ss;
    LDS_BARRIER();
    if (tid == 0) lds_red[0] = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
    LDS_BARRIER();
    float cur_scale = 1.0f / __builtin_sqrtf(lds_red[0] / (float)dim + eps);

    const float* q = queries + (uint64_t)q_idx * dim;
    float inv_sqrt_d = 1.0f / __builtin_sqrtf((float)dim);

    // 2. Dot product with norm(cur) and each pre-normalized block
    const float* ptrs[4] = { b0, b1, b2, b3 };
    {
        float dot = 0.0f;
        for (uint32_t i = tid; i < dim; i += 256) {
            dot += (cur[i] * cur_scale) * q[i];
        }
        dot = wave64_sum(dot);
        if (lane == 0) lds_red[warp] = dot;
        LDS_BARRIER();
        if (tid == 0) lds_probs[0] = (lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3]) * inv_sqrt_d;
        LDS_BARRIER();
    }
    for (uint32_t s = 0; s < n_blocks; s++) {
        const float* st = ptrs[s];
        float dot = 0.0f;
        for (uint32_t i = tid; i < dim; i += 256) {
            dot += st[i] * q[i];
        }
        dot = wave64_sum(dot);
        if (lane == 0) lds_red[warp] = dot;
        LDS_BARRIER();
        if (tid == 0) lds_probs[s + 1] = (lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3]) * inv_sqrt_d;
        LDS_BARRIER();
    }

    // 3. Softmax over 1 + n_blocks
    if (tid == 0) {
        uint32_t n_tot = 1 + n_blocks;
        float max_s = lds_probs[0];
        for (uint32_t s = 1; s < n_tot; s++) {
            if (lds_probs[s] > max_s) max_s = lds_probs[s];
        }
        float sum_exp = 0.0f;
        for (uint32_t s = 0; s < n_tot; s++) {
            float e = __builtin_expf(lds_probs[s] - max_s);
            lds_probs[s] = e;
            sum_exp += e;
        }
        float inv_sum = 1.0f / sum_exp;
        for (uint32_t s = 0; s < n_tot; s++) {
            lds_probs[s] *= inv_sum;
        }
    }
    LDS_BARRIER();

    // 4. Weighted sum
    float* o = out + (uint64_t)q_idx * dim;
    float w0 = lds_probs[0] * cur_scale;
    for (uint32_t i = tid; i < dim; i += 256) {
        float acc = w0 * cur[i];
        if (n_blocks > 0) acc += lds_probs[1] * b0[i];
        if (n_blocks > 1) acc += lds_probs[2] * b1[i];
        if (n_blocks > 2) acc += lds_probs[3] * b2[i];
        if (n_blocks > 3) acc += lds_probs[4] * b3[i];
        o[i] = acc;
    }
}

// Fused mix_attn_fused + rmsnorm (+ optional Q8_1): Grid (nq, 1, 1), Block (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void mix_attn_rmsnorm_f32(const float* __restrict__ cur,
                          const float* __restrict__ b0,
                          const float* __restrict__ b1,
                          const float* __restrict__ b2,
                          const float* __restrict__ b3,
                          uint32_t n_blocks,
                          const float* __restrict__ queries,
                          const float* __restrict__ nw0,
                          const float* __restrict__ nw1,
                          const float* __restrict__ nw2,
                          float* __restrict__ out,
                          block_q8_1_exact* __restrict__ out_q8,
                          uint32_t dim, float eps) {
    uint32_t q_idx = __builtin_amdgcn_workgroup_id_x();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        float v = cur[i];
        ss += v * v;
    }
    ss = wave64_sum(ss);
    if (lane == 0) lds_red[warp] = ss;
    LDS_BARRIER();
    if (tid == 0) lds_red[0] = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
    LDS_BARRIER();
    float cur_scale = 1.0f / __builtin_sqrtf(lds_red[0] / (float)dim + eps);

    const float* q = queries + (uint64_t)q_idx * dim;
    float inv_sqrt_d = 1.0f / __builtin_sqrtf((float)dim);
    const float* ptrs[4] = { b0, b1, b2, b3 };
    {
        float dot = 0.0f;
        for (uint32_t i = tid; i < dim; i += 256) dot += (cur[i] * cur_scale) * q[i];
        dot = wave64_sum(dot);
        if (lane == 0) lds_red[warp] = dot;
        LDS_BARRIER();
        if (tid == 0) lds_probs[0] = (lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3]) * inv_sqrt_d;
        LDS_BARRIER();
    }
    for (uint32_t s = 0; s < n_blocks; s++) {
        const float* st = ptrs[s];
        float dot = 0.0f;
        for (uint32_t i = tid; i < dim; i += 256) dot += st[i] * q[i];
        dot = wave64_sum(dot);
        if (lane == 0) lds_red[warp] = dot;
        LDS_BARRIER();
        if (tid == 0) lds_probs[s + 1] = (lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3]) * inv_sqrt_d;
        LDS_BARRIER();
    }
    if (tid == 0) {
        uint32_t n_tot = 1 + n_blocks;
        float max_s = lds_probs[0];
        for (uint32_t s = 1; s < n_tot; s++) if (lds_probs[s] > max_s) max_s = lds_probs[s];
        float sum_exp = 0.0f;
        for (uint32_t s = 0; s < n_tot; s++) {
            float e = __builtin_expf(lds_probs[s] - max_s);
            lds_probs[s] = e;
            sum_exp += e;
        }
        float inv_sum = 1.0f / sum_exp;
        for (uint32_t s = 0; s < n_tot; s++) lds_probs[s] *= inv_sum;
    }
    LDS_BARRIER();

    float* o = out + (uint64_t)q_idx * dim;
    float w0 = lds_probs[0] * cur_scale;
    float ss_out = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        float acc = w0 * cur[i];
        if (n_blocks > 0) acc += lds_probs[1] * b0[i];
        if (n_blocks > 1) acc += lds_probs[2] * b1[i];
        if (n_blocks > 2) acc += lds_probs[3] * b2[i];
        if (n_blocks > 3) acc += lds_probs[4] * b3[i];
        o[i] = acc;
        ss_out += acc * acc;
    }
    ss_out = wave64_sum(ss_out);
    if (lane == 0) lds_red[warp] = ss_out;
    LDS_BARRIER();
    if (tid == 0) lds_red[0] = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
    LDS_BARRIER();
    float out_scale = 1.0f / __builtin_sqrtf(lds_red[0] / (float)dim + eps);
    const float* nw = (q_idx == 0) ? nw0 : ((q_idx == 1) ? nw1 : nw2);
    block_q8_1_exact* oq = out_q8 ? (out_q8 + (uint64_t)q_idx * (dim >> 5)) : 0;
    for (uint32_t i = tid; i < dim; i += 256) {
        float val = o[i] * out_scale * nw[i];
        o[i] = val;
        if (oq) q8_1_store_sub32(val, tid, &oq[i >> 5]);
    }
}

// ShortConv decode (n_tokens = 1, l_cache = 4):
// history has (l_cache - 1) = 3 previous values per channel: history[c * 3 + 0..2] (oldest..newest)
// weight has 4 taps per channel: weight[c * 4 + 0..3]
// If dynamic != NULL: dynamic has 4 taps per head: dynamic[h * 4 + lag] (lag 0 = current, lag 3 = oldest)
// Updates history in-place (shifts left, stores cur[c] at history[c * 3 + 2])
// Output: out[c] = (cur[c] + static_conv + dyn_conv) / sqrt((dynamic ? 2 : 1) * 4 + 1)
// Grid: (ceil(n_channels / 256), 1, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void shortconv_decode_f32(const float* __restrict__ cur, const float* __restrict__ weight,
                          const float* __restrict__ dynamic, float* __restrict__ history,
                          const float* __restrict__ res_add,
                          float* __restrict__ out, uint32_t n_channels, uint32_t n_heads) {
    uint32_t c = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    if (c >= n_channels) return;

    float h0 = history[c * 3 + 0]; // lag 3 (oldest)
    float h1 = history[c * 3 + 1]; // lag 2
    float h2 = history[c * 3 + 2]; // lag 1 (newest)
    float h3 = cur[c];             // lag 0 (current)

    // Update history
    history[c * 3 + 0] = h1;
    history[c * 3 + 1] = h2;
    history[c * 3 + 2] = h3;

    // ggml_ssm_conv: weight[0]*h0 + weight[1]*h1 + weight[2]*h2 + weight[3]*h3
    float conv = weight[c * 4 + 0] * h0 + weight[c * 4 + 1] * h1 +
                 weight[c * 4 + 2] * h2 + weight[c * 4 + 3] * h3;

    float res;
    if (dynamic) {
        uint32_t head_dim = n_channels / n_heads;
        uint32_t h = c / head_dim;
        conv += dynamic[h * 4 + 0] * h3 + dynamic[h * 4 + 1] * h2 +
                dynamic[h * 4 + 2] * h1 + dynamic[h * 4 + 3] * h0;
        res = (h3 + conv) * (1.0f / 3.0f);
    } else {
        res = (h3 + conv) * 0.4472135955f;
    }
    out[c] = res_add ? (res_add[c] + res) : res;
}

// Fused K + V shortconv decode: Grid (2 * ceil(kv_dim / 256), 1, 1), Block (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void shortconv_kv_decode_f32(const float* __restrict__ cur_k, const float* __restrict__ wk, const float* __restrict__ dyn_k,
                             float* __restrict__ hist_k, float* __restrict__ out_k,
                             const float* __restrict__ cur_v, const float* __restrict__ wv, const float* __restrict__ dyn_v,
                             float* __restrict__ hist_v, float* __restrict__ out_v,
                             uint32_t kv_dim, uint32_t n_heads) {
    uint32_t wgs_per_kv = (kv_dim + 255) >> 8;
    uint32_t wg = __builtin_amdgcn_workgroup_id_x();
    int is_v = (wg >= wgs_per_kv);
    uint32_t local_wg = is_v ? (wg - wgs_per_kv) : wg;
    uint32_t c = local_wg * 256 + __builtin_amdgcn_workitem_id_x();
    if (c >= kv_dim) return;

    const float* cur = is_v ? cur_v : cur_k;
    const float* weight = is_v ? wv : wk;
    const float* dynamic = is_v ? dyn_v : dyn_k;
    float* history = is_v ? hist_v : hist_k;
    float* out = is_v ? out_v : out_k;

    float h0 = history[c * 3 + 0];
    float h1 = history[c * 3 + 1];
    float h2 = history[c * 3 + 2];
    float h3 = cur[c];

    history[c * 3 + 0] = h1;
    history[c * 3 + 1] = h2;
    history[c * 3 + 2] = h3;

    float conv = weight[c * 4 + 0] * h0 + weight[c * 4 + 1] * h1 +
                 weight[c * 4 + 2] * h2 + weight[c * 4 + 3] * h3;

    float res;
    if (dynamic) {
        uint32_t head_dim = kv_dim / n_heads;
        uint32_t h = c / head_dim;
        conv += dynamic[h * 4 + 0] * h3 + dynamic[h * 4 + 1] * h2 +
                dynamic[h * 4 + 2] * h1 + dynamic[h * 4 + 3] * h0;
        res = (h3 + conv) * (1.0f / 3.0f);
    } else {
        res = (h3 + conv) * 0.4472135955f;
    }
    out[c] = res;
}

// Fused MoE weighted reduction + FFN post shortconv + residual add
// Grid: (ceil(dim / 256), 1, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_reduce_shortconv_f32(const float* __restrict__ exp_outs, const float* __restrict__ exp_weights,
                              const float* __restrict__ weight, float* __restrict__ history,
                              const float* __restrict__ res_add, float* __restrict__ out, uint32_t dim) {
    uint32_t c = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    if (c >= dim) return;

    float h3 = 0.0f;
    for (int k = 0; k < 8; k++) {
        h3 += exp_weights[k] * exp_outs[(uint64_t)k * dim + c];
    }

    float h0 = history[c * 3 + 0];
    float h1 = history[c * 3 + 1];
    float h2 = history[c * 3 + 2];

    history[c * 3 + 0] = h1;
    history[c * 3 + 1] = h2;
    history[c * 3 + 2] = h3;

    float conv = weight[c * 4 + 0] * h0 + weight[c * 4 + 1] * h1 +
                 weight[c * 4 + 2] * h2 + weight[c * 4 + 3] * h3;
    float res = (h3 + conv) * 0.4472135955f;
    out[c] = res_add[c] + res;
}

// MoE Router Top-K (n_expert = 128, top_k = 8) on GPU in 1 Wave64!
// logits[128], bias[128], out_ids[8], out_weights[8]
static __attribute__((address_space(3), loader_uninitialized)) float lds_s[128];
static __attribute__((address_space(3), loader_uninitialized)) float lds_p[128];

// 32-WG float4 Router + Atomic-Counter Last-WG Top-8 Selection
// Grid: (32, 1, 1), Block: (64, 1, 1) -> 4 rows/WG, 16 lanes/row
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void moe_router_fused32_f32(const uint16_t* __restrict__ W, const float* __restrict__ x,
                            const float* __restrict__ bias, float* __restrict__ logits,
                            int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
                            uint32_t* __restrict__ done_cnt,
                            uint32_t out_dim, uint32_t in_dim, float weights_scale) {
    uint32_t lane = __builtin_amdgcn_workitem_id_x() & 63;
    uint32_t sub_id = lane >> 4;
    uint32_t sub_lane = lane & 15;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 4 + sub_id;
    if (row < out_dim) {
        const uint4* w8 = (const uint4*)(W + (uint64_t)row * in_dim);
        const float4* x4 = (const float4*)x;
        uint32_t n8 = in_dim >> 3;
        float sum = 0.0f;
        for (uint32_t i = sub_lane; i < n8; i += 16) {
            uint4 wv = w8[i];
            float4 xv0 = x4[i * 2];
            float4 xv1 = x4[i * 2 + 1];
            sum += bf16_to_f32((uint16_t)(wv.x & 0xFFFFu)) * xv0.x
                 + bf16_to_f32((uint16_t)(wv.x >> 16)) * xv0.y
                 + bf16_to_f32((uint16_t)(wv.y & 0xFFFFu)) * xv0.z
                 + bf16_to_f32((uint16_t)(wv.y >> 16)) * xv0.w
                 + bf16_to_f32((uint16_t)(wv.z & 0xFFFFu)) * xv1.x
                 + bf16_to_f32((uint16_t)(wv.z >> 16)) * xv1.y
                 + bf16_to_f32((uint16_t)(wv.w & 0xFFFFu)) * xv1.z
                 + bf16_to_f32((uint16_t)(wv.w >> 16)) * xv1.w;
        }
        sum = subwave16_sum(sum);
        if (sub_lane == 0) logits[row] = sum;
    }
    __asm__ __volatile__("s_wait_storecnt 0" ::: "memory");
    uint32_t ticket = 0;
    if (lane == 0) {
        ticket = __scoped_atomic_fetch_add(done_cnt, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
    }
    ticket = __builtin_amdgcn_readfirstlane(ticket);
    if (ticket == 31u) {
        if (lane == 0) __scoped_atomic_store_n(done_cnt, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        float p0 = 1.0f / (1.0f + __builtin_expf(-logits[lane]));
        float p1 = 1.0f / (1.0f + __builtin_expf(-logits[lane + 64]));
        float s0 = p0 + (bias ? bias[lane] : 0.0f);
        float s1 = p1 + (bias ? bias[lane + 64] : 0.0f);
        lds_s[lane] = s0;
        lds_s[lane + 64] = s1;
        lds_p[lane] = p0;
        lds_p[lane + 64] = p1;
        LDS_BARRIER();
        if (lane == 0) {
            float wsum = 0.0f;
            for (int k = 0; k < 8; k++) {
                float best_s = -1e30f;
                int best_i = 0;
                for (int e = 0; e < 128; e++) {
                    if (lds_s[e] > best_s) {
                        best_s = lds_s[e];
                        best_i = e;
                    }
                }
                out_ids[k] = best_i;
                float w = lds_p[best_i];
                out_weights[k] = w;
                wsum += w;
                lds_s[best_i] = -1e30f;
            }
            float inv = weights_scale / (wsum > 1e-20f ? wsum : 1e-20f);
            for (int k = 0; k < 8; k++) {
                out_weights[k] *= inv;
            }
        }
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void moe_router_topk_f32(const float* __restrict__ logits, const float* __restrict__ bias,
                         int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
                         float weights_scale) {
    uint32_t lane = __builtin_amdgcn_workitem_id_x();
    // Each lane holds 2 experts: lane and lane + 64
    float p0 = 1.0f / (1.0f + __builtin_expf(-logits[lane]));
    float p1 = 1.0f / (1.0f + __builtin_expf(-logits[lane + 64]));
    float s0 = p0 + (bias ? bias[lane] : 0.0f);
    float s1 = p1 + (bias ? bias[lane + 64] : 0.0f);

    lds_s[lane] = s0;
    lds_s[lane + 64] = s1;
    lds_p[lane] = p0;
    lds_p[lane + 64] = p1;
    LDS_BARRIER();

    if (lane == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < 8; k++) {
            float best_s = -1e30f;
            int best_i = 0;
            for (int e = 0; e < 128; e++) {
                if (lds_s[e] > best_s) {
                    best_s = lds_s[e];
                    best_i = e;
                }
            }
            out_ids[k] = best_i;
            float w = lds_p[best_i];
            out_weights[k] = w;
            wsum += w;
            lds_s[best_i] = -1e30f;
        }
        float inv = weights_scale / (wsum > 1e-20f ? wsum : 1e-20f);
        for (int k = 0; k < 8; k++) {
            out_weights[k] *= inv;
        }
    }
}

// Fused Q/K/R clip_l2 + V rmsnorm
// Grid: (n_head + 2*n_head_kv + n_head, 1, 1) = (64, 1, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qkv_r_post_f32(float* __restrict__ Q, const float* __restrict__ qc,
                    float* __restrict__ K, float* __restrict__ V,
                    float* __restrict__ R, const float* __restrict__ rc,
                    const float* __restrict__ tau_ptr,
                    uint16_t* __restrict__ K_cache, uint16_t* __restrict__ V_cache,
                    const uint32_t* __restrict__ pos_ptr, uint32_t capacity,
                    uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim, uint32_t n_rel,
                    float qk_clip, float rel_clip, float eps) {
    uint32_t wg = __builtin_amdgcn_workgroup_id_x();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;

    float* xr;
    const float* scale_vec = 0;
    uint32_t dim;
    uint32_t row;
    int is_v = 0;
    float threshold = 0.0f;
    float tau_mul = 1.0f;

    if (wg < n_head) {
        row = wg; xr = Q + (uint64_t)row * head_dim; scale_vec = qc; dim = head_dim;
        threshold = qk_clip; if (tau_ptr) tau_mul = *tau_ptr;
    } else if (wg < n_head + n_head_kv) {
        row = wg - n_head; xr = K + (uint64_t)row * head_dim; dim = head_dim;
        threshold = qk_clip;
    } else if (wg < n_head + 2 * n_head_kv) {
        row = wg - n_head - n_head_kv; xr = V + (uint64_t)row * head_dim; dim = head_dim;
        is_v = 1;
    } else {
        row = wg - n_head - 2 * n_head_kv; xr = R + (uint64_t)row * n_rel; scale_vec = rc; dim = n_rel;
        threshold = rel_clip; if (tau_ptr) tau_mul = *tau_ptr;
    }

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        float v = xr[i];
        if (scale_vec) {
            v *= scale_vec[row * dim + i];
            xr[i] = v;
        }
        ss += v * v;
    }
    ss = wave64_sum(ss);
    if (lane == 0) lds_red[warp] = ss;
    LDS_BARRIER();
    if (tid == 0) {
        lds_red[0] = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
    }
    LDS_BARRIER();

    float factor;
    if (is_v) {
        factor = 1.0f / __builtin_sqrtf(lds_red[0] / (float)dim + eps);
    } else {
        float norm = __builtin_sqrtf(lds_red[0]);
        factor = (norm > threshold ? (threshold / norm) : 1.0f) * tau_mul;
    }
    for (uint32_t i = tid; i < dim; i += 256) {
        float v = xr[i] * factor;
        xr[i] = v;
        if (K_cache && wg >= n_head && wg < n_head + 2 * n_head_kv) {
            uint32_t slot = (*pos_ptr) & (capacity - 1);
            uint64_t off = ((uint64_t)slot * n_head_kv + row) * head_dim + i;
            uint16_t* dst = is_v ? V_cache : K_cache;
            dst[off] = f32_to_fp16_bits(v);
        }
    }
}

// Batched Q/K/R clip_l2 + V rmsnorm for M <= 4: Grid (2*n_head + 2*n_head_kv, M, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qkv_r_post_m4_f32(float* __restrict__ Q, const float* __restrict__ qc,
                       float* __restrict__ K, float* __restrict__ V,
                       float* __restrict__ R, const float* __restrict__ rc,
                       uint32_t apply_tau, const uint32_t* __restrict__ pos_ptr, float inv_floor, float alpha,
                       uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim, uint32_t n_rel,
                       float qk_clip, float rel_clip, float eps) {
    uint32_t wg = __builtin_amdgcn_workgroup_id_x();
    uint32_t t = __builtin_amdgcn_workgroup_id_y();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;

    float* xr;
    const float* scale_vec = 0;
    uint32_t dim;
    uint32_t row;
    int is_v = 0;
    int do_tau = 0;
    float threshold = 0.0f;

    if (wg < n_head) {
        row = wg; xr = Q + ((uint64_t)t * n_head + row) * head_dim; scale_vec = qc; dim = head_dim;
        threshold = qk_clip; do_tau = (int)apply_tau;
    } else if (wg < n_head + n_head_kv) {
        row = wg - n_head; xr = K + ((uint64_t)t * n_head_kv + row) * head_dim; dim = head_dim;
        threshold = qk_clip;
    } else if (wg < n_head + 2 * n_head_kv) {
        row = wg - n_head - n_head_kv; xr = V + ((uint64_t)t * n_head_kv + row) * head_dim; dim = head_dim;
        is_v = 1;
    } else {
        row = wg - n_head - 2 * n_head_kv; xr = R + ((uint64_t)t * n_head + row) * n_rel; scale_vec = rc; dim = n_rel;
        threshold = rel_clip; do_tau = (int)apply_tau;
    }

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        float v = xr[i];
        if (scale_vec) {
            v *= scale_vec[(uint64_t)row * dim + i];
            xr[i] = v;
        }
        ss += v * v;
    }
    ss = wave64_sum(ss);
    if (lane == 0) lds_red[warp] = ss;
    LDS_BARRIER();
    if (tid == 0) {
        lds_red[0] = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
    }
    LDS_BARRIER();

    float factor;
    if (is_v) {
        factor = 1.0f / __builtin_sqrtf(lds_red[0] / (float)dim + eps);
    } else {
        float norm = __builtin_sqrtf(lds_red[0]);
        float tau_mul = 1.0f;
        if (do_tau) {
            float u = ((float)(pos_ptr[0] + t) + 1.0f) * inv_floor;
            if (u < 1.0f) u = 1.0f;
            tau_mul = 1.0f + alpha * __builtin_logf(u);
        }
        factor = (norm > threshold ? (threshold / norm) : 1.0f) * tau_mul;
    }
    for (uint32_t i = tid; i < dim; i += 256) {
        xr[i] *= factor;
    }
}

// Situ Activation:
// gate_up[k * (2*ffn) + 0..ffn-1] = gate, gate_up[k * (2*ffn) + ffn..2*ffn-1] = up
// out[k * ffn + i] = beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void situ_mul_f32(const float* __restrict__ gate_up, float* __restrict__ out,
                  uint32_t ffn_dim, float beta, float lb) {
    uint32_t tid = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    uint32_t k = __builtin_amdgcn_workgroup_id_y();
    if (tid >= ffn_dim) return;

    float g = gate_up[k * (2 * ffn_dim) + tid];
    float u = gate_up[k * (2 * ffn_dim) + ffn_dim + tid];
    float sig = 1.0f / (1.0f + __builtin_expf(-g));
    float tg = fast_tanhf(g / beta) * beta;
    float act = tg * sig;
    if (lb > 0.0f) {
        u = fast_tanhf(u / lb) * lb;
    }
    out[k * ffn_dim + tid] = act * u;
}

// MoE weighted reduction across top_k=8 experts
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_reduce_f32(const float* __restrict__ exp_outs, const float* __restrict__ exp_weights,
                    float* __restrict__ out, uint32_t dim) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    if (i >= dim) return;
    float acc = 0.0f;
    for (int k = 0; k < 8; k++) {
        acc += exp_weights[k] * exp_outs[(uint64_t)k * dim + i];
    }
    out[i] = acc;
}

// Simple elementwise helpers
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void vec_add_f32(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, uint32_t n) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    if (i < n) c[i] = a[i] + b[i];
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void vec_mul_sigmoid_f32(float* __restrict__ a, const float* __restrict__ gate, uint32_t n) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    if (i < n) {
        float s = 1.0f / (1.0f + __builtin_expf(-gate[i]));
        a[i] *= s;
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void loop_control_f32(const float* __restrict__ cur, const float* __restrict__ msg,
                      const float* __restrict__ gain_in, const float* __restrict__ forget_in,
                      float* __restrict__ out, uint32_t n) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    if (i < n) {
        float g = fast_tanhf(gain_in[i]);
        float f = fast_tanhf(forget_in[i]);
        out[i] = cur[i] - f * cur[i] + g * msg[i];
    }
}

static __attribute__((address_space(3), loader_uninitialized)) float lds_ctrl_red2[4];

// Batched 3-way ctrl_down_norm for Q/K/V: Grid (64, 3, 1), Block (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void ctrl_down_norm3_f32(const uint16_t* __restrict__ W0, const uint16_t* __restrict__ W1, const uint16_t* __restrict__ W2,
                         const float* __restrict__ cur0, const float* __restrict__ cur1, const float* __restrict__ cur2,
                         const float* __restrict__ msg, float* __restrict__ out_gate, uint32_t dim, float eps) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;
    uint32_t row = __builtin_amdgcn_workgroup_id_x();
    uint32_t c = __builtin_amdgcn_workgroup_id_y();

    const uint16_t* W_down = (c == 0) ? W0 : ((c == 1) ? W1 : W2);
    const float* cur_c = (c == 0) ? cur0 : ((c == 1) ? cur1 : cur2);
    const float* msg_c = msg + (uint64_t)c * dim;

    float ss_c = 0.0f, ss_m = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        float vc = cur_c[i];
        float vm = msg_c[i];
        ss_c += vc * vc;
        ss_m += vm * vm;
    }
    ss_c = wave64_sum(ss_c);
    ss_m = wave64_sum(ss_m);
    if (lane == 0) {
        lds_red[warp] = ss_c;
        lds_ctrl_red2[warp] = ss_m;
    }
    LDS_BARRIER();
    if (tid == 0) {
        lds_red[0] = 1.0f / __builtin_sqrtf((lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3]) / (float)dim + eps);
        lds_ctrl_red2[0] = 1.0f / __builtin_sqrtf((lds_ctrl_red2[0] + lds_ctrl_red2[1] + lds_ctrl_red2[2] + lds_ctrl_red2[3]) / (float)dim + eps);
    }
    LDS_BARRIER();
    float sc = lds_red[0];
    float sm = lds_ctrl_red2[0];

    const uint16_t* w_row = W_down + (uint64_t)row * (2 * dim);
    float acc = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        acc += (cur_c[i] * sc) * bf16_to_f32(w_row[i]) + (msg_c[i] * sm) * bf16_to_f32(w_row[dim + i]);
    }
    acc = wave64_sum(acc);
    if (lane == 0) lds_red[warp] = acc;
    LDS_BARRIER();
    if (tid == 0) {
        out_gate[(uint64_t)c * 64 + row] = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
    }
}

// Batched 3-way loop_control_apply for Q/K/V: Grid (ceil(dim / 32), 3, 1), Block (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void loop_control_apply3_f32(const uint16_t* __restrict__ Wg0, const uint16_t* __restrict__ Wg1, const uint16_t* __restrict__ Wg2,
                             const uint16_t* __restrict__ Wf0, const uint16_t* __restrict__ Wf1, const uint16_t* __restrict__ Wf2,
                             const float* __restrict__ gate,
                             const float* __restrict__ cur0, const float* __restrict__ cur1, const float* __restrict__ cur2,
                             const float* __restrict__ msg,
                             float* __restrict__ out0, float* __restrict__ out1, float* __restrict__ out2,
                             uint32_t dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    uint32_t c = __builtin_amdgcn_workgroup_id_y();
    if (row >= dim) return;

    const uint16_t* W_gain = (c == 0) ? Wg0 : ((c == 1) ? Wg1 : Wg2);
    const uint16_t* W_forget = (c == 0) ? Wf0 : ((c == 1) ? Wf1 : Wf2);
    const float* cur_c = (c == 0) ? cur0 : ((c == 1) ? cur1 : cur2);
    float* out_c = (c == 0) ? out0 : ((c == 1) ? out1 : out2);

    const float4* gp = (const float4*)(gate + (uint64_t)c * 64 + sub_lane * 8);
    float4 g0 = gp[0], g1 = gp[1];

    uint4 wgv = *(const uint4*)(W_gain + (uint64_t)row * 64 + sub_lane * 8);
    float sg = bf16_to_f32((uint16_t)(wgv.x & 0xFFFFu)) * g0.x
             + bf16_to_f32((uint16_t)(wgv.x >> 16)) * g0.y
             + bf16_to_f32((uint16_t)(wgv.y & 0xFFFFu)) * g0.z
             + bf16_to_f32((uint16_t)(wgv.y >> 16)) * g0.w
             + bf16_to_f32((uint16_t)(wgv.z & 0xFFFFu)) * g1.x
             + bf16_to_f32((uint16_t)(wgv.z >> 16)) * g1.y
             + bf16_to_f32((uint16_t)(wgv.w & 0xFFFFu)) * g1.z
             + bf16_to_f32((uint16_t)(wgv.w >> 16)) * g1.w;

    uint4 wfv = *(const uint4*)(W_forget + (uint64_t)row * 64 + sub_lane * 8);
    float sf = bf16_to_f32((uint16_t)(wfv.x & 0xFFFFu)) * g0.x
             + bf16_to_f32((uint16_t)(wfv.x >> 16)) * g0.y
             + bf16_to_f32((uint16_t)(wfv.y & 0xFFFFu)) * g0.z
             + bf16_to_f32((uint16_t)(wfv.y >> 16)) * g0.w
             + bf16_to_f32((uint16_t)(wfv.z & 0xFFFFu)) * g1.x
             + bf16_to_f32((uint16_t)(wfv.z >> 16)) * g1.y
             + bf16_to_f32((uint16_t)(wfv.w & 0xFFFFu)) * g1.z
             + bf16_to_f32((uint16_t)(wfv.w >> 16)) * g1.w;

    sg = subwave8_sum(sg);
    sf = subwave8_sum(sf);
    if (sub_lane == 0) {
        float g = fast_tanhf(sg);
        float f = fast_tanhf(sf);
        float cv = cur_c[row];
        out_c[row] = cv - f * cv + g * msg[(uint64_t)c * dim + row];
    }
}

// Fused rmsnorm(cur) + rmsnorm(msg) + gemv_f32(ctrl_down): 64 WGs x 256 threads
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void ctrl_down_norm_f32(const uint16_t* __restrict__ W_down, const float* __restrict__ cur, const float* __restrict__ msg,
                        float* __restrict__ out_gate, uint32_t dim, float eps) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;
    uint32_t row = __builtin_amdgcn_workgroup_id_x();

    float ss_c = 0.0f, ss_m = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        float vc = cur[i];
        float vm = msg[i];
        ss_c += vc * vc;
        ss_m += vm * vm;
    }
    ss_c = wave64_sum(ss_c);
    ss_m = wave64_sum(ss_m);
    if (lane == 0) {
        lds_red[warp] = ss_c;
        lds_ctrl_red2[warp] = ss_m;
    }
    LDS_BARRIER();
    if (tid == 0) {
        lds_red[0] = 1.0f / __builtin_sqrtf((lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3]) / (float)dim + eps);
        lds_ctrl_red2[0] = 1.0f / __builtin_sqrtf((lds_ctrl_red2[0] + lds_ctrl_red2[1] + lds_ctrl_red2[2] + lds_ctrl_red2[3]) / (float)dim + eps);
    }
    LDS_BARRIER();
    float sc = lds_red[0];
    float sm = lds_ctrl_red2[0];

    const uint16_t* w_row = W_down + (uint64_t)row * (2 * dim);
    float acc = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        acc += (cur[i] * sc) * bf16_to_f32(w_row[i]) + (msg[i] * sm) * bf16_to_f32(w_row[dim + i]);
    }
    acc = wave64_sum(acc);
    if (lane == 0) lds_red[warp] = acc;
    LDS_BARRIER();
    if (tid == 0) {
        out_gate[row] = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
    }
}

// Fused gemv_f32(ctrl_gain) + gemv_f32(ctrl_forget) + loop_control_f32 (rank=64, 8 threads/row, 32 rows/WG)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void loop_control_apply_f32(const uint16_t* __restrict__ W_gain, const uint16_t* __restrict__ W_forget,
                            const float* __restrict__ gate, const float* __restrict__ cur, const float* __restrict__ msg,
                            float* __restrict__ out, uint32_t dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    if (row >= dim) return;

    const float4* gp = (const float4*)(gate + sub_lane * 8);
    float4 g0 = gp[0], g1 = gp[1];

    uint4 wgv = *(const uint4*)(W_gain + (uint64_t)row * 64 + sub_lane * 8);
    float sg = bf16_to_f32((uint16_t)(wgv.x & 0xFFFFu)) * g0.x
             + bf16_to_f32((uint16_t)(wgv.x >> 16)) * g0.y
             + bf16_to_f32((uint16_t)(wgv.y & 0xFFFFu)) * g0.z
             + bf16_to_f32((uint16_t)(wgv.y >> 16)) * g0.w
             + bf16_to_f32((uint16_t)(wgv.z & 0xFFFFu)) * g1.x
             + bf16_to_f32((uint16_t)(wgv.z >> 16)) * g1.y
             + bf16_to_f32((uint16_t)(wgv.w & 0xFFFFu)) * g1.z
             + bf16_to_f32((uint16_t)(wgv.w >> 16)) * g1.w;

    uint4 wfv = *(const uint4*)(W_forget + (uint64_t)row * 64 + sub_lane * 8);
    float sf = bf16_to_f32((uint16_t)(wfv.x & 0xFFFFu)) * g0.x
             + bf16_to_f32((uint16_t)(wfv.x >> 16)) * g0.y
             + bf16_to_f32((uint16_t)(wfv.y & 0xFFFFu)) * g0.z
             + bf16_to_f32((uint16_t)(wfv.y >> 16)) * g0.w
             + bf16_to_f32((uint16_t)(wfv.z & 0xFFFFu)) * g1.x
             + bf16_to_f32((uint16_t)(wfv.z >> 16)) * g1.y
             + bf16_to_f32((uint16_t)(wfv.w & 0xFFFFu)) * g1.z
             + bf16_to_f32((uint16_t)(wfv.w >> 16)) * g1.w;

    sg = subwave8_sum(sg);
    sf = subwave8_sum(sf);
    if (sub_lane == 0) {
        float g = fast_tanhf(sg);
        float f = fast_tanhf(sf);
        float c = cur[row];
        out[row] = c - f * c + g * msg[row];
    }
}

// Batched ctrl_down_norm for M <= 4: Grid (64, M, 1), Block (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void ctrl_down_norm_m4_f32(const uint16_t* __restrict__ W_down, const float* __restrict__ cur, const float* __restrict__ msg,
                           float* __restrict__ out_gate, uint32_t msg_stride, uint32_t ctrl, uint32_t dim, float eps) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;
    uint32_t row = __builtin_amdgcn_workgroup_id_x();
    uint32_t t = __builtin_amdgcn_workgroup_id_y();

    const float* cur_t = cur + (uint64_t)t * dim;
    const float* msg_t = msg + ((uint64_t)t * msg_stride + ctrl) * dim;

    float ss_c = 0.0f, ss_m = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        float vc = cur_t[i];
        float vm = msg_t[i];
        ss_c += vc * vc;
        ss_m += vm * vm;
    }
    ss_c = wave64_sum(ss_c);
    ss_m = wave64_sum(ss_m);
    if (lane == 0) {
        lds_red[warp] = ss_c;
        lds_ctrl_red2[warp] = ss_m;
    }
    LDS_BARRIER();
    if (tid == 0) {
        lds_red[0] = 1.0f / __builtin_sqrtf((lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3]) / (float)dim + eps);
        lds_ctrl_red2[0] = 1.0f / __builtin_sqrtf((lds_ctrl_red2[0] + lds_ctrl_red2[1] + lds_ctrl_red2[2] + lds_ctrl_red2[3]) / (float)dim + eps);
    }
    LDS_BARRIER();
    float sc = lds_red[0];
    float sm = lds_ctrl_red2[0];

    const uint16_t* w_row = W_down + (uint64_t)row * (2 * dim);
    float acc = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        acc += (cur_t[i] * sc) * bf16_to_f32(w_row[i]) + (msg_t[i] * sm) * bf16_to_f32(w_row[dim + i]);
    }
    acc = wave64_sum(acc);
    if (lane == 0) lds_red[warp] = acc;
    LDS_BARRIER();
    if (tid == 0) {
        out_gate[(uint64_t)t * 64 + row] = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
    }
}

// Batched loop_control_apply for M <= 4: Grid (ceil(dim / 32), M, 1), Block (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void loop_control_apply_m4_f32(const uint16_t* __restrict__ W_gain, const uint16_t* __restrict__ W_forget,
                               const float* __restrict__ gate, const float* __restrict__ cur, const float* __restrict__ msg,
                               float* __restrict__ out, uint32_t msg_stride, uint32_t ctrl, uint32_t dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    uint32_t t = __builtin_amdgcn_workgroup_id_y();
    if (row >= dim) return;

    const float4* gp = (const float4*)(gate + (uint64_t)t * 64 + sub_lane * 8);
    float4 g0 = gp[0], g1 = gp[1];

    uint4 wgv = *(const uint4*)(W_gain + (uint64_t)row * 64 + sub_lane * 8);
    float sg = bf16_to_f32((uint16_t)(wgv.x & 0xFFFFu)) * g0.x
             + bf16_to_f32((uint16_t)(wgv.x >> 16)) * g0.y
             + bf16_to_f32((uint16_t)(wgv.y & 0xFFFFu)) * g0.z
             + bf16_to_f32((uint16_t)(wgv.y >> 16)) * g0.w
             + bf16_to_f32((uint16_t)(wgv.z & 0xFFFFu)) * g1.x
             + bf16_to_f32((uint16_t)(wgv.z >> 16)) * g1.y
             + bf16_to_f32((uint16_t)(wgv.w & 0xFFFFu)) * g1.z
             + bf16_to_f32((uint16_t)(wgv.w >> 16)) * g1.w;

    uint4 wfv = *(const uint4*)(W_forget + (uint64_t)row * 64 + sub_lane * 8);
    float sf = bf16_to_f32((uint16_t)(wfv.x & 0xFFFFu)) * g0.x
             + bf16_to_f32((uint16_t)(wfv.x >> 16)) * g0.y
             + bf16_to_f32((uint16_t)(wfv.y & 0xFFFFu)) * g0.z
             + bf16_to_f32((uint16_t)(wfv.y >> 16)) * g0.w
             + bf16_to_f32((uint16_t)(wfv.z & 0xFFFFu)) * g1.x
             + bf16_to_f32((uint16_t)(wfv.z >> 16)) * g1.y
             + bf16_to_f32((uint16_t)(wfv.w & 0xFFFFu)) * g1.z
             + bf16_to_f32((uint16_t)(wfv.w >> 16)) * g1.w;

    sg = subwave8_sum(sg);
    sf = subwave8_sum(sf);
    if (sub_lane == 0) {
        float g = fast_tanhf(sg);
        float f = fast_tanhf(sf);
        float c = cur[(uint64_t)t * dim + row];
        float m = msg[((uint64_t)t * msg_stride + ctrl) * dim + row];
        out[(uint64_t)t * dim + row] = c - f * c + g * m;
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void logit_softcap_f32(float* __restrict__ logits, uint32_t n, float cap) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    if (i < n) {
        logits[i] = fast_tanhf(logits[i] / cap) * cap;
    }
}

// Store K, V into FP16 KV cache at position `pos & (capacity - 1)`
// K_cache / V_cache layout: [capacity, n_head_kv, head_dim] in uint16_t (FP16)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void kv_store_f16(const float* __restrict__ K, const float* __restrict__ V,
                  uint16_t* __restrict__ K_cache, uint16_t* __restrict__ V_cache,
                  const uint32_t* __restrict__ pos_ptr, uint32_t capacity, uint32_t kv_dim) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    if (i >= kv_dim) return;
    uint32_t slot = (*pos_ptr) & (capacity - 1);
    uint64_t off = (uint64_t)slot * kv_dim + i;
    K_cache[off] = f32_to_fp16_bits(K[i]);
    V_cache[off] = f32_to_fp16_bits(V[i]);
}

// Decode Attention with Relative Position Bias + Sink Logit (1 Wave64 per query head)
// Grid: (n_head, 1, 1), Block: (64, 1, 1)
// Q: [n_head, head_dim]
// K_cache, V_cache: [capacity, n_head_kv, head_dim] (FP16)
// R: [n_head, n_rel], rel_bias: [n_extent, n_rel], sinks: [n_head]
// GQA-Grouped Split-KV FlashDecoding (FP16 KV cache, 3 Q heads per 1 KV head)
// Grid: (n_head_kv, n_splits, 1), Block: (64, 1, 1)
// split_out layout: [(split_id * n_head + h) * (head_dim + 2) + (0..head_dim-1=acc, head_dim=m, head_dim+1=l)]
static __attribute__((address_space(3), loader_uninitialized)) float lds_swa_acc[4][128];
static __attribute__((address_space(3), loader_uninitialized)) float lds_swa_m[4];
static __attribute__((address_space(3), loader_uninitialized)) float lds_swa_l[4];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void attn_rel_split_f32(const float* __restrict__ Q,
                        const uint16_t* __restrict__ K_cache,
                        const uint16_t* __restrict__ V_cache,
                        const float* __restrict__ R,
                        const float* __restrict__ rel_bias,
                        float* __restrict__ split_out,
                        const uint32_t* __restrict__ pos_ptr,
                        uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
                        uint32_t capacity, uint32_t window,
                        uint32_t n_rel, uint32_t n_extent, float qk_scale, uint32_t n_splits) {
    uint32_t kv_h = __builtin_amdgcn_workgroup_id_x();
    uint32_t split_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t lane = __builtin_amdgcn_workitem_id_x();
    uint32_t gqa = n_head / n_head_kv; // 3
    uint32_t h_base = kv_h * gqa;
    uint32_t pos = *pos_ptr;

    uint32_t start = (pos + 1 > window) ? (pos + 1 - window) : 0;
    uint32_t total_len = pos + 1 - start;
    uint32_t chunk = (total_len + n_splits - 1) / n_splits;
    uint32_t t_beg = start + split_id * chunk;
    uint32_t t_end = t_beg + chunk;
    if (t_end > pos + 1) t_end = pos + 1;

    uint32_t out_stride = head_dim + 2;
    if (t_beg >= t_end) {
        for (uint32_t g = 0; g < gqa; g++) {
            float* so = split_out + (uint64_t)(split_id * n_head + h_base + g) * out_stride;
            so[lane] = 0.0f;
            so[lane + 64] = 0.0f;
            if (lane == 0) {
                so[head_dim] = -1e30f;
                so[head_dim + 1] = 0.0f;
            }
        }
        return;
    }

    float q0[3], q1[3], rh[3];
    float m_i[3], l_i[3], acc0[3], acc1[3];
    for (uint32_t g = 0; g < gqa; g++) {
        uint32_t h = h_base + g;
        const float* qh = Q + (uint64_t)h * head_dim;
        q0[g] = qh[lane];
        q1[g] = qh[lane + 64];
        rh[g] = (lane < n_rel) ? R[(uint64_t)h * n_rel + lane] : 0.0f;
        m_i[g] = -1e30f;
        l_i[g] = 0.0f;
        acc0[g] = 0.0f;
        acc1[g] = 0.0f;
    }

    uint32_t kv_stride = n_head_kv * head_dim;
    for (uint32_t t = t_beg; t < t_end; t++) {
        uint32_t slot = t & (capacity - 1);
        uint64_t k_off = (uint64_t)slot * kv_stride + (uint64_t)kv_h * head_dim;
        float k0 = fp16_to_f32(K_cache[k_off + lane]);
        float k1 = fp16_to_f32(K_cache[k_off + lane + 64]);
        float v0 = fp16_to_f32(V_cache[k_off + lane]);
        float v1 = fp16_to_f32(V_cache[k_off + lane + 64]);

        uint32_t dist = pos - t;
        float rb_w = (dist < n_extent && lane < n_rel) ? rel_bias[(uint64_t)dist * n_rel + lane] : 0.0f;

        for (uint32_t g = 0; g < gqa; g++) {
            float qk = wave64_sum(q0[g] * k0 + q1[g] * k1) * qk_scale;
            float rel_b = 0.0f;
            if (dist < n_extent) {
                union { float f; int i; } u;
                u.f = subwave16_sum(rb_w * rh[g]);
                u.i = __builtin_amdgcn_readfirstlane(u.i);
                rel_b = u.f;
            }
            float score = qk + rel_b;
            float m_new = score > m_i[g] ? score : m_i[g];
            float alpha = (l_i[g] > 0.0f) ? __builtin_expf(m_i[g] - m_new) : 0.0f;
            float p = __builtin_expf(score - m_new);
            l_i[g] = l_i[g] * alpha + p;
            acc0[g] = acc0[g] * alpha + p * v0;
            acc1[g] = acc1[g] * alpha + p * v1;
            m_i[g] = m_new;
        }
    }

    for (uint32_t g = 0; g < gqa; g++) {
        float* so = split_out + (uint64_t)(split_id * n_head + h_base + g) * out_stride;
        so[lane] = acc0[g];
        so[lane + 64] = acc1[g];
        if (lane == 0) {
            so[head_dim] = m_i[g];
            so[head_dim + 1] = l_i[g];
        }
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void attn_rel_decode_f32(const float* __restrict__ Q,
                         const uint16_t* __restrict__ K_cache,
                         const uint16_t* __restrict__ V_cache,
                         const float* __restrict__ R,
                         const float* __restrict__ rel_bias,
                         const float* __restrict__ sinks,
                         float* __restrict__ out,
                         const uint32_t* __restrict__ pos_ptr,
                         uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
                         uint32_t capacity, uint32_t window,
                         uint32_t n_rel, uint32_t n_extent, float qk_scale) {
    uint32_t h = __builtin_amdgcn_workgroup_id_x();
    uint32_t lane = __builtin_amdgcn_workitem_id_x();
    uint32_t kv_h = h / (n_head / n_head_kv);
    uint32_t pos = *pos_ptr;

    uint32_t start = (pos + 1 > window) ? (pos + 1 - window) : 0;
    const float* qh = Q + (uint64_t)h * head_dim;
    const float* rh = R + (uint64_t)h * n_rel;
    float sink_t = sinks[h];

    // Load Q into registers (head_dim = 128 -> 2 elements per lane in Wave64!)
    float q0 = qh[lane];
    float q1 = qh[lane + 64];

    // Online softmax with sink logit `sink_t`:
    // exp(s - t) / (1 + sum(exp(s - t))) => initial max = 0.0f, sum_exp = 1.0f (representing sink!)
    // Actually, using unshifted score: sink has score = sink_t, value = 0!
    float m_i = sink_t;
    float l_i = 1.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    uint32_t kv_stride = n_head_kv * head_dim;
    for (uint32_t t = start; t <= pos; t++) {
        uint32_t slot = t & (capacity - 1);
        uint64_t k_off = (uint64_t)slot * kv_stride + (uint64_t)kv_h * head_dim;
        float k0 = fp16_to_f32(K_cache[k_off + lane]);
        float k1 = fp16_to_f32(K_cache[k_off + lane + 64]);
        float qk = wave64_sum(q0 * k0 + q1 * k1) * qk_scale;

        // Relative position bias: dist = pos - t
        uint32_t dist = pos - t;
        float rel_b = 0.0f;
        if (dist < n_extent && lane < n_rel) {
            rel_b = rel_bias[(uint64_t)dist * n_rel + lane] * rh[lane];
        }
        rel_b = wave64_sum(rel_b);
        float score = qk + rel_b;

        float m_new = score > m_i ? score : m_i;
        float alpha = __builtin_expf(m_i - m_new);
        float p = __builtin_expf(score - m_new);
        l_i = l_i * alpha + p;

        float v0 = fp16_to_f32(V_cache[k_off + lane]);
        float v1 = fp16_to_f32(V_cache[k_off + lane + 64]);
        acc0 = acc0 * alpha + p * v0;
        acc1 = acc1 * alpha + p * v1;
        m_i = m_new;
    }

    float inv_l = 1.0f / l_i;
    float* oh = out + (uint64_t)h * head_dim;
    oh[lane]      = acc0 * inv_l;
    oh[lane + 64] = acc1 * inv_l;
}

static __attribute__((address_space(3), loader_uninitialized)) float lds_v[256];
static __attribute__((address_space(3), loader_uninitialized)) uint32_t lds_i[256];

// Store K, V into SoA Q4_0 KV cache at position `pos & (capacity - 1)`
// Layout: [capacity, nb_row, 16 B qs] followed by [capacity, nb_row, 2 B d] (0% overhead)
// Grid: (kv_dim / 32, 1, 1) = (32, 1, 1), Block: (32, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(32, 32)))
void kv_store_q4_0(const float* __restrict__ K, const float* __restrict__ V,
                   uint8_t* __restrict__ K_cache, uint8_t* __restrict__ V_cache,
                   const uint32_t* __restrict__ pos_ptr, uint32_t capacity, uint32_t kv_dim) {
    uint32_t blk = __builtin_amdgcn_workgroup_id_x();
    uint32_t lane = __builtin_amdgcn_workitem_id_x();
    uint32_t elem = blk * 32 + lane;
    uint32_t slot = (*pos_ptr) & (capacity - 1);
    uint32_t nb_row = kv_dim >> 5;
    uint64_t out_blk = (uint64_t)slot * nb_row + blk;
    uint64_t d_plane_off = (uint64_t)capacity * nb_row * 16;

    // Quantize K
    {
        float x = K[elem];
        float ax = x < 0.0f ? -x : x;
        float max_v = wave32_max(ax);
        float d = max_v / 7.5f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        int q = (int)(x * id + 8.5f);
        if (q < 0) q = 0;
        if (q > 15) q = 15;
        int q_hi = __builtin_amdgcn_ds_bpermute((int)((lane + 16) << 2), q);
        if (lane < 16) {
            K_cache[out_blk * 16 + lane] = (uint8_t)(q | (q_hi << 4));
        }
        if (lane == 0) {
            ((uint16_t*)(K_cache + d_plane_off))[out_blk] = f32_to_fp16_bits(d);
        }
    }
    // Quantize V
    {
        float x = V[elem];
        float ax = x < 0.0f ? -x : x;
        float max_v = wave32_max(ax);
        float d = max_v / 7.5f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        int q = (int)(x * id + 8.5f);
        if (q < 0) q = 0;
        if (q > 15) q = 15;
        int q_hi = __builtin_amdgcn_ds_bpermute((int)((lane + 16) << 2), q);
        if (lane < 16) {
            V_cache[out_blk * 16 + lane] = (uint8_t)(q | (q_hi << 4));
        }
        if (lane == 0) {
            ((uint16_t*)(V_cache + d_plane_off))[out_blk] = f32_to_fp16_bits(d);
        }
    }
}

// GQA-Grouped Split-KV FlashDecoding (SoA Q4_0 KV cache, 3 Q heads per 1 KV head)
// Grid: (n_head_kv, n_splits, 1), Block: (64, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void attn_rel_split_q4_0(const float* __restrict__ Q,
                         const uint8_t* __restrict__ K_cache,
                         const uint8_t* __restrict__ V_cache,
                         const float* __restrict__ R,
                         const float* __restrict__ rel_bias,
                         float* __restrict__ split_out,
                         const uint32_t* __restrict__ pos_ptr,
                         uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
                         uint32_t capacity, uint32_t window,
                         uint32_t n_rel, uint32_t n_extent, float qk_scale, uint32_t n_splits) {
    uint32_t kv_h = __builtin_amdgcn_workgroup_id_x();
    uint32_t split_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t lane = __builtin_amdgcn_workitem_id_x();
    uint32_t gqa = n_head / n_head_kv; // 3
    uint32_t h_base = kv_h * gqa;
    uint32_t pos = *pos_ptr;

    uint32_t start = (pos + 1 > window) ? (pos + 1 - window) : 0;
    uint32_t total_len = pos + 1 - start;
    uint32_t chunk = (total_len + n_splits - 1) / n_splits;
    uint32_t t_beg = start + split_id * chunk;
    uint32_t t_end = t_beg + chunk;
    if (t_end > pos + 1) t_end = pos + 1;

    uint32_t out_stride = head_dim + 2;
    if (t_beg >= t_end) {
        for (uint32_t g = 0; g < gqa; g++) {
            float* so = split_out + (uint64_t)(split_id * n_head + h_base + g) * out_stride;
            so[lane] = 0.0f;
            so[lane + 64] = 0.0f;
            if (lane == 0) {
                so[head_dim] = -1e30f;
                so[head_dim + 1] = 0.0f;
            }
        }
        return;
    }

    float q0[3], q1[3], rh[3];
    float m_i[3], l_i[3], acc0[3], acc1[3];
    for (uint32_t g = 0; g < gqa; g++) {
        uint32_t h = h_base + g;
        const float* qh = Q + (uint64_t)h * head_dim;
        q0[g] = qh[lane];
        q1[g] = qh[lane + 64];
        rh[g] = (lane < n_rel) ? R[(uint64_t)h * n_rel + lane] : 0.0f;
        m_i[g] = -1e30f;
        l_i[g] = 0.0f;
        acc0[g] = 0.0f;
        acc1[g] = 0.0f;
    }

    uint32_t nb_per_head = head_dim >> 5;
    uint32_t nb_row = n_head_kv * nb_per_head;
    uint64_t d_plane_off = (uint64_t)capacity * nb_row * 16;
    const uint16_t* k_d_base = (const uint16_t*)(K_cache + d_plane_off);
    const uint16_t* v_d_base = (const uint16_t*)(V_cache + d_plane_off);
    uint32_t b0 = lane >> 5;
    uint32_t b1 = 2 + (lane >> 5);
    uint32_t byte_idx = lane & 15;
    uint32_t shift = ((lane >> 4) & 1) * 4;
    uint32_t cap_mask = capacity - 1;

    for (uint32_t t = t_beg; t < t_end; t++) {
        uint32_t slot = t & cap_mask;
        uint64_t kb_off = (uint64_t)slot * nb_row + (uint64_t)kv_h * nb_per_head;
        uint2 kd = *(const uint2*)(k_d_base + kb_off);
        uint2 vd = *(const uint2*)(v_d_base + kb_off);
        float kd0 = fp16_to_f32((lane < 32) ? (uint16_t)(kd.x & 0xFFFFu) : (uint16_t)(kd.x >> 16));
        float kd1 = fp16_to_f32((lane < 32) ? (uint16_t)(kd.y & 0xFFFFu) : (uint16_t)(kd.y >> 16));
        float vd0 = fp16_to_f32((lane < 32) ? (uint16_t)(vd.x & 0xFFFFu) : (uint16_t)(vd.x >> 16));
        float vd1 = fp16_to_f32((lane < 32) ? (uint16_t)(vd.y & 0xFFFFu) : (uint16_t)(vd.y >> 16));
        const uint8_t* kq = K_cache + kb_off * 16;
        const uint8_t* vq = V_cache + kb_off * 16;
        float k0 = kd0 * (float)((int)((kq[(uint64_t)b0 * 16 + byte_idx] >> shift) & 0xF) - 8);
        float k1 = kd1 * (float)((int)((kq[(uint64_t)b1 * 16 + byte_idx] >> shift) & 0xF) - 8);
        float v0 = vd0 * (float)((int)((vq[(uint64_t)b0 * 16 + byte_idx] >> shift) & 0xF) - 8);
        float v1 = vd1 * (float)((int)((vq[(uint64_t)b1 * 16 + byte_idx] >> shift) & 0xF) - 8);

        uint32_t dist = pos - t;
        float rb_w = (dist < n_extent && lane < n_rel) ? rel_bias[(uint64_t)dist * n_rel + lane] : 0.0f;

        for (uint32_t g = 0; g < gqa; g++) {
            float qk = wave64_sum(q0[g] * k0 + q1[g] * k1) * qk_scale;
            float rel_b = 0.0f;
            if (dist < n_extent) {
                union { float f; int i; } u;
                u.f = subwave16_sum(rb_w * rh[g]);
                u.i = __builtin_amdgcn_readfirstlane(u.i);
                rel_b = u.f;
            }
            float score = qk + rel_b;
            float m_new = score > m_i[g] ? score : m_i[g];
            float alpha = (l_i[g] > 0.0f) ? __builtin_expf(m_i[g] - m_new) : 0.0f;
            float p = __builtin_expf(score - m_new);
            l_i[g] = l_i[g] * alpha + p;
            acc0[g] = acc0[g] * alpha + p * v0;
            acc1[g] = acc1[g] * alpha + p * v1;
            m_i[g] = m_new;
        }
    }

    for (uint32_t g = 0; g < gqa; g++) {
        float* so = split_out + (uint64_t)(split_id * n_head + h_base + g) * out_stride;
        so[lane] = acc0[g];
        so[lane + 64] = acc1[g];
        if (lane == 0) {
            so[head_dim] = m_i[g];
            so[head_dim + 1] = l_i[g];
        }
    }
}

// Log-Sum-Exp Combine for Split-KV FlashDecoding + Sink + Optional Sigmoid Gate
// Grid: (n_head, 1, 1), Block: (64, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void attn_rel_combine_f32(const float* __restrict__ split_out,
                          const float* __restrict__ sinks,
                          const float* __restrict__ gate,
                          float* __restrict__ out,
                          block_q8_1_exact* __restrict__ out_q8,
                          uint32_t n_head, uint32_t head_dim, uint32_t n_splits) {
    uint32_t h = __builtin_amdgcn_workgroup_id_x();
    uint32_t lane = __builtin_amdgcn_workitem_id_x();
    uint32_t out_stride = head_dim + 2;

    float m_tot = sinks[h];
    float l_tot = 1.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint32_t s = 0; s < n_splits; s++) {
        const float* so = split_out + (uint64_t)(s * n_head + h) * out_stride;
        float m_s = so[head_dim];
        float l_s = so[head_dim + 1];
        if (l_s > 0.0f) {
            float m_new = m_s > m_tot ? m_s : m_tot;
            float alpha = __builtin_expf(m_tot - m_new);
            float beta = __builtin_expf(m_s - m_new);
            l_tot = l_tot * alpha + l_s * beta;
            acc0 = acc0 * alpha + so[lane] * beta;
            acc1 = acc1 * alpha + so[lane + 64] * beta;
            m_tot = m_new;
        }
    }

    float inv_l = 1.0f / l_tot;
    float r0 = acc0 * inv_l;
    float r1 = acc1 * inv_l;
    if (gate) {
        const float* gh = gate + (uint64_t)h * head_dim;
        r0 *= 1.0f / (1.0f + __builtin_expf(-gh[lane]));
        r1 *= 1.0f / (1.0f + __builtin_expf(-gh[lane + 64]));
    }
    float* oh = out + (uint64_t)h * head_dim;
    oh[lane]      = r0;
    oh[lane + 64] = r1;
    if (out_q8) {
        block_q8_1_exact* oq = out_q8 + (uint64_t)h * (head_dim >> 5);
        q8_1_store_sub32(r0, lane, &oq[lane >> 5]);
        q8_1_store_sub32(r1, lane, &oq[2 + (lane >> 5)]);
    }
}

// Decode Attention over Q4_0 KV cache (1 Wave64 per query head, head_dim = 128)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void attn_rel_decode_q4_0(const float* __restrict__ Q,
                          const uint8_t* __restrict__ K_cache,
                          const uint8_t* __restrict__ V_cache,
                          const float* __restrict__ R,
                          const float* __restrict__ rel_bias,
                          const float* __restrict__ sinks,
                          float* __restrict__ out,
                          const uint32_t* __restrict__ pos_ptr,
                          uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
                          uint32_t capacity, uint32_t window,
                          uint32_t n_rel, uint32_t n_extent, float qk_scale) {
    uint32_t h = __builtin_amdgcn_workgroup_id_x();
    uint32_t lane = __builtin_amdgcn_workitem_id_x();
    uint32_t kv_h = h / (n_head / n_head_kv);
    uint32_t pos = *pos_ptr;

    uint32_t start = (pos + 1 > window) ? (pos + 1 - window) : 0;
    const float* qh = Q + (uint64_t)h * head_dim;
    const float* rh = R + (uint64_t)h * n_rel;
    float sink_t = sinks[h];

    float q0 = qh[lane];
    float q1 = qh[lane + 64];

    float m_i = sink_t;
    float l_i = 1.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    uint32_t nb_per_head = head_dim >> 5; // 4
    uint32_t nb_row = n_head_kv * nb_per_head; // 32
    uint64_t d_plane_off = (uint64_t)capacity * nb_row * 16;
    const uint16_t* k_d_base = (const uint16_t*)(K_cache + d_plane_off);
    const uint16_t* v_d_base = (const uint16_t*)(V_cache + d_plane_off);
    uint32_t b0 = lane >> 5;       // 0 or 1
    uint32_t b1 = 2 + (lane >> 5); // 2 or 3
    uint32_t byte_idx = lane & 15;
    uint32_t shift = ((lane >> 4) & 1) * 4;

    for (uint32_t t = start; t <= pos; t++) {
        uint32_t slot = t & (capacity - 1);
        uint64_t kb_off = (uint64_t)slot * nb_row + (uint64_t)kv_h * nb_per_head;
        uint2 kd = *(const uint2*)(k_d_base + kb_off);
        float kd0 = fp16_to_f32((lane < 32) ? (uint16_t)(kd.x & 0xFFFFu) : (uint16_t)(kd.x >> 16));
        float kd1 = fp16_to_f32((lane < 32) ? (uint16_t)(kd.y & 0xFFFFu) : (uint16_t)(kd.y >> 16));
        const uint8_t* kq = K_cache + kb_off * 16;
        float k0 = kd0 * (float)((int)((kq[(uint64_t)b0 * 16 + byte_idx] >> shift) & 0xF) - 8);
        float k1 = kd1 * (float)((int)((kq[(uint64_t)b1 * 16 + byte_idx] >> shift) & 0xF) - 8);
        float qk = wave64_sum(q0 * k0 + q1 * k1) * qk_scale;

        uint32_t dist = pos - t;
        float rel_b = 0.0f;
        if (dist < n_extent && lane < n_rel) {
            rel_b = rel_bias[(uint64_t)dist * n_rel + lane] * rh[lane];
        }
        rel_b = wave64_sum(rel_b);
        float score = qk + rel_b;

        float m_new = score > m_i ? score : m_i;
        float alpha = __builtin_expf(m_i - m_new);
        float p = __builtin_expf(score - m_new);
        l_i = l_i * alpha + p;

        uint2 vd = *(const uint2*)(v_d_base + kb_off);
        float vd0 = fp16_to_f32((lane < 32) ? (uint16_t)(vd.x & 0xFFFFu) : (uint16_t)(vd.x >> 16));
        float vd1 = fp16_to_f32((lane < 32) ? (uint16_t)(vd.y & 0xFFFFu) : (uint16_t)(vd.y >> 16));
        const uint8_t* vq = V_cache + kb_off * 16;
        float v0 = vd0 * (float)((int)((vq[(uint64_t)b0 * 16 + byte_idx] >> shift) & 0xF) - 8);
        float v1 = vd1 * (float)((int)((vq[(uint64_t)b1 * 16 + byte_idx] >> shift) & 0xF) - 8);
        acc0 = acc0 * alpha + p * v0;
        acc1 = acc1 * alpha + p * v1;
        m_i = m_new;
    }

    float inv_l = 1.0f / l_i;
    float* oh = out + (uint64_t)h * head_dim;
    oh[lane]      = acc0 * inv_l;
    oh[lane + 64] = acc1 * inv_l;
}

// GPU Argmax over `n_vocab` floats -> single uint32_t
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void argmax_f32(const float* __restrict__ logits, uint32_t* __restrict__ out_id, uint32_t n) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();

    float best_v = -1e30f;
    uint32_t best_i = 0;
    for (uint32_t i = tid; i < n; i += 256) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    lds_v[tid] = best_v;
    lds_i[tid] = best_i;
    LDS_BARRIER();

    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (lds_v[tid + s] > lds_v[tid]) {
                lds_v[tid] = lds_v[tid + s];
                lds_i[tid] = lds_i[tid + s];
            }
        }
        LDS_BARRIER();
    }
    if (tid == 0) *out_id = lds_i[0];
}

// Lookup 1 token row from Q4_K embedding table [n_vocab, n_embd] -> out[n_embd]
// Grid: (ceil(n_embd / 256), 1, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void embed_lookup_q4_k(const block_q4_K* __restrict__ embd, const uint32_t* __restrict__ tok_id,
                       float* __restrict__ out, uint32_t n_embd) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    if (i >= n_embd) return;
    uint32_t id = *tok_id;
    uint32_t nb = n_embd >> 8;
    const block_q4_K* row = embd + (uint64_t)id * nb;

    uint32_t b = i >> 8;
    uint32_t rem = i & 255;
    float d = fp16_to_f32(row[b].d);
    float dmin = fp16_to_f32(row[b].dmin);

    uint32_t chunk = rem >> 6;        // 0..3 (each 64 elements)
    uint32_t sub = (rem >> 5) & 1;    // 0 or 1 (low or high nibble)
    uint32_t l = rem & 31;
    uint32_t is = chunk * 2 + sub;

    uint8_t sc, m;
    get_scale_min_k4((int)is, row[b].scales, &sc, &m);
    uint8_t byte = row[b].qs[chunk * 32 + l];
    uint8_t q = (sub == 0) ? (byte & 0xF) : (byte >> 4);
    out[i] = d * (float)sc * (float)q - dmin * (float)m;
}

// Compute tau = 1.0f + alpha * logf(max(1.0f, (pos + 1.0f) / floor)) and optionally increment pos
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void compute_tau_f32(const uint32_t* __restrict__ pos_ptr, float* __restrict__ tau_out,
                     float inv_floor, float alpha) {
    if (__builtin_amdgcn_workitem_id_x() == 0) {
        float x = ((float)(*pos_ptr) + 1.0f) * inv_floor;
        if (x < 1.0f) x = 1.0f;
        *tau_out = 1.0f + alpha * __builtin_logf(x);
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void inc_pos_u32(uint32_t* __restrict__ pos_ptr) {
    if (__builtin_amdgcn_workitem_id_x() == 0) {
        (*pos_ptr)++;
    }
}

// Scale a vector by a scalar stored in device memory (*tau_ptr)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void vec_scale_dev_f32(float* __restrict__ x, const float* __restrict__ scalar_ptr, uint32_t n) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    if (i < n) {
        x[i] *= (*scalar_ptr);
    }
}

// Batched MoE kernels for Prefill: wg_z = token index t in 0..M-1
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_gemv_iq3_s_batch(const block_iq3_s* __restrict__ W, const float* __restrict__ x_all,
                          const int32_t* __restrict__ expert_ids_all, float* __restrict__ y_all,
                          uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * WARPS_PER_BLOCK + warp;
    uint32_t k_idx = __builtin_amdgcn_workgroup_id_y();
    uint32_t t = __builtin_amdgcn_workgroup_id_z();
    if (row >= out_dim) return;

    int32_t exp_id = expert_ids_all[(uint64_t)t * 8 + k_idx];
    const float* x = x_all + (uint64_t)t * in_dim;
    uint32_t nb = in_dim >> 8;
    const block_iq3_s* w_row = W + ((uint64_t)exp_id * out_dim + row) * nb;
    uint32_t total_sub = nb << 3;
    float sum = 0.0f;
    for (uint32_t s = lane; s < total_sub; s += 64) {
        sum += dot_iq3_s_sub32(&w_row[s >> 3], s & 7, x + (s << 5));
    }
    sum = wave64_sum(sum);
    if (lane == 0) y_all[((uint64_t)t * 8 + k_idx) * out_dim + row] = sum;
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_gemv_iq3_xxs_batch(const block_iq3_xxs* __restrict__ W, const float* __restrict__ x_all,
                            const int32_t* __restrict__ expert_ids_all, float* __restrict__ y_all,
                            uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * WARPS_PER_BLOCK + warp;
    uint32_t k_idx = __builtin_amdgcn_workgroup_id_y();
    uint32_t t = __builtin_amdgcn_workgroup_id_z();
    if (row >= out_dim) return;

    int32_t exp_id = expert_ids_all[(uint64_t)t * 8 + k_idx];
    const float* x = x_all + (uint64_t)t * in_dim;
    uint32_t nb = in_dim >> 8;
    const block_iq3_xxs* w_row = W + ((uint64_t)exp_id * out_dim + row) * nb;
    uint32_t total_sub = nb << 3;
    float sum = 0.0f;
    for (uint32_t s = lane; s < total_sub; s += 64) {
        sum += dot_iq3_xxs_sub32(&w_row[s >> 3], s & 7, x + (s << 5));
    }
    sum = wave64_sum(sum);
    if (lane == 0) y_all[((uint64_t)t * 8 + k_idx) * out_dim + row] = sum;
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_gemv_q5_0_batch(const block_q5_0* __restrict__ W, const float* __restrict__ x_all,
                         const int32_t* __restrict__ expert_ids_all, float* __restrict__ y_all,
                         uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * WARPS_PER_BLOCK + warp;
    uint32_t k_idx = __builtin_amdgcn_workgroup_id_y();
    uint32_t t = __builtin_amdgcn_workgroup_id_z();
    if (row >= out_dim) return;

    int32_t exp_id = expert_ids_all[(uint64_t)t * 8 + k_idx];
    uint32_t nb = in_dim >> 5;
    const block_q5_0* w_row = W + ((uint64_t)exp_id * out_dim + row) * nb;
    const float* x = x_all + ((uint64_t)t * 8 + k_idx) * in_dim;
    float sum = 0.0f;
    for (uint32_t b = lane; b < nb; b += 64) {
        float d = fp16_to_f32(w_row[b].d);
        uint32_t qh;
        __builtin_memcpy(&qh, w_row[b].qh, 4);
        const float4* x4 = (const float4*)(x + (b << 5));
        float bsum = 0.0f;
        for (int j = 0; j < 4; j++) {
            uint32_t qw;
            __builtin_memcpy(&qw, w_row[b].qs + j * 4, 4);
            float4 xv0 = x4[j];
            float4 xv1 = x4[j + 4];
            uint32_t j4 = j * 4;
            bsum += (float)((int)((qw & 0x0F) | (((qh >> (j4 + 0)) & 1) << 4)) - 16) * xv0.x;
            bsum += (float)((int)(((qw >> 8) & 0x0F) | (((qh >> (j4 + 1)) & 1) << 4)) - 16) * xv0.y;
            bsum += (float)((int)(((qw >> 16) & 0x0F) | (((qh >> (j4 + 2)) & 1) << 4)) - 16) * xv0.z;
            bsum += (float)((int)(((qw >> 24) & 0x0F) | (((qh >> (j4 + 3)) & 1) << 4)) - 16) * xv0.w;
            bsum += (float)((int)(((qw >> 4) & 0x0F) | (((qh >> (j4 + 16)) & 1) << 4)) - 16) * xv1.x;
            bsum += (float)((int)(((qw >> 12) & 0x0F) | (((qh >> (j4 + 17)) & 1) << 4)) - 16) * xv1.y;
            bsum += (float)((int)(((qw >> 20) & 0x0F) | (((qh >> (j4 + 18)) & 1) << 4)) - 16) * xv1.z;
            bsum += (float)((int)((qw >> 28) | (((qh >> (j4 + 19)) & 1) << 4)) - 16) * xv1.w;
        }
        sum += d * bsum;
    }
    sum = wave64_sum(sum);
    if (lane == 0) y_all[((uint64_t)t * 8 + k_idx) * out_dim + row] = sum;
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_gemv_iq4_nl_batch(const block_iq4_nl* __restrict__ W, const float* __restrict__ x_all,
                           const int32_t* __restrict__ expert_ids_all, float* __restrict__ y_all,
                           uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * WARPS_PER_BLOCK + warp;
    uint32_t k_idx = __builtin_amdgcn_workgroup_id_y();
    uint32_t t = __builtin_amdgcn_workgroup_id_z();
    if (row >= out_dim) return;

    int32_t exp_id = expert_ids_all[(uint64_t)t * 8 + k_idx];
    uint32_t nb = in_dim >> 5;
    const block_iq4_nl* w_row = W + ((uint64_t)exp_id * out_dim + row) * nb;
    const float* x = x_all + ((uint64_t)t * 8 + k_idx) * in_dim;
    float sum = 0.0f;
    for (uint32_t b = lane; b < nb; b += 64) {
        float d = fp16_to_f32(w_row[b].d);
        const float4* x4 = (const float4*)(x + (b << 5));
        float bsum = 0.0f;
        for (int j = 0; j < 4; j++) {
            uint32_t qw;
            __builtin_memcpy(&qw, w_row[b].qs + j * 4, 4);
            float4 xv0 = x4[j];
            float4 xv1 = x4[j + 4];
            bsum += (float)kvalues_iq4nl[qw & 0x0F] * xv0.x
                  + (float)kvalues_iq4nl[(qw >> 8) & 0x0F] * xv0.y
                  + (float)kvalues_iq4nl[(qw >> 16) & 0x0F] * xv0.z
                  + (float)kvalues_iq4nl[(qw >> 24) & 0x0F] * xv0.w
                  + (float)kvalues_iq4nl[(qw >> 4) & 0x0F] * xv1.x
                  + (float)kvalues_iq4nl[(qw >> 12) & 0x0F] * xv1.y
                  + (float)kvalues_iq4nl[(qw >> 20) & 0x0F] * xv1.z
                  + (float)kvalues_iq4nl[qw >> 28] * xv1.w;
        }
        sum += d * bsum;
    }
    sum = wave64_sum(sum);
    if (lane == 0) y_all[((uint64_t)t * 8 + k_idx) * out_dim + row] = sum;
}

// ============================================================================
// Wave64 Batched GEMV for M <= 4 (8 threads/row, 32 rows/WG, w[16] half-subblock)
// Grid: (ceil(out_dim / 32), 1, 1), Block: (256, 1, 1)
// ============================================================================
static inline void gemm_m4_q4_k_row(const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                    uint32_t M, uint32_t row, uint32_t out_dim, uint32_t sub_lane, uint32_t in_dim) {
    uint32_t nb = in_dim >> 8;
    uint64_t total_blocks = (uint64_t)out_dim * nb;
    const uint8_t* qp_row = W + ((uint64_t)row * nb) * 128;
    const uint8_t* mp_row = W + total_blocks * 128 + ((uint64_t)row * nb) * 16;
    uint32_t total_sub = nb << 3;
    float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t s = sub_lane; s < total_sub; s += 8) {
        uint32_t b = s >> 3;
        uint32_t is = s & 7;
        uint4 mv = *(const uint4*)(mp_row + (uint64_t)b * 16);
        float d = fp16_to_f32((uint16_t)(mv.x & 0xFFFFu));
        float dmin = fp16_to_f32((uint16_t)(mv.x >> 16));
        const uint8_t* scales = (const uint8_t*)&mv + 4;
        uint8_t sc, m;
        get_scale_min_k4((int)is, scales, &sc, &m);
        float ds = d * (float)sc;
        float dm = dmin * (float)m;
        uint32_t chunk = is >> 1;
        uint32_t sub = is & 1;
        const uint4* q4 = (const uint4*)(qp_row + (uint64_t)b * 128 + chunk * 32);
        uint32_t x_off = (b << 8) + is * 32;
        float sq[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float sx[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t shift = sub * 4;
        for (int h = 0; h < 2; h++) {
            uint4 qv = q4[h];
            uint32_t qws[4] = { qv.x >> shift, qv.y >> shift, qv.z >> shift, qv.w >> shift };
            float w[16];
            for (int l = 0; l < 4; l++) {
                uint32_t qw = qws[l];
                w[l*4+0] = (float)(qw & 0xF);
                w[l*4+1] = (float)((qw >> 8) & 0xF);
                w[l*4+2] = (float)((qw >> 16) & 0xF);
                w[l*4+3] = (float)((qw >> 24) & 0xF);
            }
            for (uint32_t t = 0; t < M; t++) {
                const float4* x4 = (const float4*)(x + (uint64_t)t * in_dim + x_off + h * 16);
                float4 xv0 = x4[0], xv1 = x4[1], xv2 = x4[2], xv3 = x4[3];
                sq[t] += w[0]*xv0.x + w[1]*xv0.y + w[2]*xv0.z + w[3]*xv0.w
                       + w[4]*xv1.x + w[5]*xv1.y + w[6]*xv1.z + w[7]*xv1.w
                       + w[8]*xv2.x + w[9]*xv2.y + w[10]*xv2.z + w[11]*xv2.w
                       + w[12]*xv3.x + w[13]*xv3.y + w[14]*xv3.z + w[15]*xv3.w;
                sx[t] += xv0.x + xv0.y + xv0.z + xv0.w + xv1.x + xv1.y + xv1.z + xv1.w
                       + xv2.x + xv2.y + xv2.z + xv2.w + xv3.x + xv3.y + xv3.z + xv3.w;
            }
        }
        for (uint32_t t = 0; t < M; t++) {
            sum[t] += ds * sq[t] - dm * sx[t];
        }
    }
    for (uint32_t t = 0; t < M; t++) {
        float s = subwave8_sum(sum[t]);
        if (sub_lane == 0) y[(uint64_t)t * out_dim + row] = s;
    }
}



__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_m4_q4_k(const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                  uint32_t M, uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    if (row >= out_dim) return;
    gemm_m4_q4_k_row(W, x, y, M, row, out_dim, sub_lane, in_dim);
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_m4_q4_k_qkvr(const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Wk,
                       const uint8_t* __restrict__ Wv, const uint8_t* __restrict__ Wr,
                       const float* __restrict__ xq, const float* __restrict__ xk, const float* __restrict__ xv,
                       float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv, float* __restrict__ yr,
                       uint32_t M, uint32_t q_dim, uint32_t kv_dim, uint32_t r_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t grow = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    if (grow < q_dim) {
        gemm_m4_q4_k_row(Wq, xq, yq, M, grow, q_dim, sub_lane, in_dim);
    } else if (grow < q_dim + kv_dim) {
        gemm_m4_q4_k_row(Wk, xk, yk, M, grow - q_dim, kv_dim, sub_lane, in_dim);
    } else if (grow < q_dim + 2 * kv_dim) {
        gemm_m4_q4_k_row(Wv, xv, yv, M, grow - q_dim - kv_dim, kv_dim, sub_lane, in_dim);
    } else if (grow < q_dim + 2 * kv_dim + r_dim) {
        gemm_m4_q4_k_row(Wr, xq, yr, M, grow - q_dim - 2 * kv_dim, r_dim, sub_lane, in_dim);
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_m4_q6_k(const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                  uint32_t M, uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    if (row >= out_dim) return;

    uint32_t nb = in_dim >> 8;
    uint64_t total_blocks = (uint64_t)out_dim * nb;
    const uint8_t* qp_row = W + ((uint64_t)row * nb) * 208;
    const uint16_t* dp_row = (const uint16_t*)(W + total_blocks * 208) + (uint64_t)row * nb;
    uint32_t total_sub = nb << 3;
    float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t s = sub_lane; s < total_sub; s += 8) {
        uint32_t b = s >> 3;
        uint32_t sub = s & 7;
        uint32_t half_idx = sub >> 2;
        uint32_t qtr = sub & 3;
        float d = fp16_to_f32(dp_row[b]);
        const uint8_t* qp = qp_row + (uint64_t)b * 208;
        const uint8_t* ql = qp + half_idx * 64 + ((qtr & 1) * 32);
        const uint8_t* qh = qp + 128 + half_idx * 32;
        const int8_t* sc = (const int8_t*)(qp + 192 + half_idx * 8 + qtr * 2);
        uint32_t shift_qh = qtr * 2;
        uint32_t shift_ql = (qtr >> 1) * 4;
        uint32_t x_off = (b << 8) + sub * 32;

        float d0 = d * (float)sc[0];
        float w[16];
        for (int l = 0; l < 16; l++) {
            int8_t q0 = (int8_t)(((ql[l] >> shift_ql) & 0xF) | (((qh[l] >> shift_qh) & 3) << 4)) - 32;
            w[l] = (float)q0;
        }
        for (uint32_t t = 0; t < M; t++) {
            const float4* x4 = (const float4*)(x + (uint64_t)t * in_dim + x_off);
            float4 xv0 = x4[0], xv1 = x4[1], xv2 = x4[2], xv3 = x4[3];
            sum[t] += d0 * (w[0]*xv0.x + w[1]*xv0.y + w[2]*xv0.z + w[3]*xv0.w
                          + w[4]*xv1.x + w[5]*xv1.y + w[6]*xv1.z + w[7]*xv1.w
                          + w[8]*xv2.x + w[9]*xv2.y + w[10]*xv2.z + w[11]*xv2.w
                          + w[12]*xv3.x + w[13]*xv3.y + w[14]*xv3.z + w[15]*xv3.w);
        }

        float d1 = d * (float)sc[1];
        for (int l = 0; l < 16; l++) {
            int8_t q1 = (int8_t)(((ql[16+l] >> shift_ql) & 0xF) | (((qh[16+l] >> shift_qh) & 3) << 4)) - 32;
            w[l] = (float)q1;
        }
        for (uint32_t t = 0; t < M; t++) {
            const float4* x4 = (const float4*)(x + (uint64_t)t * in_dim + x_off + 16);
            float4 xv0 = x4[0], xv1 = x4[1], xv2 = x4[2], xv3 = x4[3];
            sum[t] += d1 * (w[0]*xv0.x + w[1]*xv0.y + w[2]*xv0.z + w[3]*xv0.w
                          + w[4]*xv1.x + w[5]*xv1.y + w[6]*xv1.z + w[7]*xv1.w
                          + w[8]*xv2.x + w[9]*xv2.y + w[10]*xv2.z + w[11]*xv2.w
                          + w[12]*xv3.x + w[13]*xv3.y + w[14]*xv3.z + w[15]*xv3.w);
        }
    }
    for (uint32_t t = 0; t < M; t++) {
        float s = subwave8_sum(sum[t]);
        if (sub_lane == 0) y[(uint64_t)t * out_dim + row] = s;
    }
}



static inline void gemm_m4_q8_0_row(const block_q8_0* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                    uint32_t M, uint32_t row, uint32_t out_dim, uint32_t sub_lane, uint32_t in_dim) {
    uint32_t nb = in_dim >> 5;
    const block_q8_0* w_row = W + (uint64_t)row * nb;
    float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t b = sub_lane; b < nb; b += 8) {
        float d = fp16_to_f32(w_row[b].d);
        float bsum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int h = 0; h < 2; h++) {
            float w[16];
            for (int l = 0; l < 16; l++) w[l] = (float)w_row[b].qs[h * 16 + l];
            for (uint32_t t = 0; t < M; t++) {
                const float4* x4 = (const float4*)(x + (uint64_t)t * in_dim + (b << 5) + h * 16);
                float4 xv0 = x4[0], xv1 = x4[1], xv2 = x4[2], xv3 = x4[3];
                bsum[t] += w[0]*xv0.x + w[1]*xv0.y + w[2]*xv0.z + w[3]*xv0.w
                         + w[4]*xv1.x + w[5]*xv1.y + w[6]*xv1.z + w[7]*xv1.w
                         + w[8]*xv2.x + w[9]*xv2.y + w[10]*xv2.z + w[11]*xv2.w
                         + w[12]*xv3.x + w[13]*xv3.y + w[14]*xv3.z + w[15]*xv3.w;
            }
        }
        for (uint32_t t = 0; t < M; t++) {
            sum[t] += d * bsum[t];
        }
    }
    for (uint32_t t = 0; t < M; t++) {
        float s = subwave8_sum(sum[t]);
        if (sub_lane == 0) y[(uint64_t)t * out_dim + row] = s;
    }
}



__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_m4_q8_0(const block_q8_0* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                  uint32_t M, uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    if (row >= out_dim) return;
    gemm_m4_q8_0_row(W, x, y, M, row, out_dim, sub_lane, in_dim);
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_m4_q8_0_gate_sink(const block_q8_0* __restrict__ Wg, const block_q8_0* __restrict__ Ws,
                            const float* __restrict__ x, float* __restrict__ yg, float* __restrict__ ys,
                            uint32_t M, uint32_t g_dim, uint32_t s_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t grow = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    if (grow < g_dim) {
        gemm_m4_q8_0_row(Wg, x, yg, M, grow, g_dim, sub_lane, in_dim);
    } else if (grow < g_dim + s_dim) {
        gemm_m4_q8_0_row(Ws, x, ys, M, grow - g_dim, s_dim, sub_lane, in_dim);
    }
}

// ============================================================================
// Wave64 Grouped MoE for M <= 4
// IQ3_S / IQ3_XXS: 8 threads/row, 32 rows/WG -> Grid: (ceil(out_dim / 32), 128, 1)
// Q5_0  / IQ4_NL : 4 threads/row, 64 rows/WG -> Grid: (ceil(out_dim / 64), 128, 1)
// ============================================================================
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_grouped_m4_iq3_s(const uint8_t* __restrict__ W, const float* __restrict__ x_all,
                          const uint32_t* __restrict__ exp_counts, const uint32_t* __restrict__ exp_offsets,
                          const uint32_t* __restrict__ pair_tok, const uint32_t* __restrict__ pair_slot,
                          float* __restrict__ y_all, uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    if (row >= out_dim) return;

    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 8;
    uint64_t blk_base = ((uint64_t)exp_id * out_dim + row) * nb;
    const uint8_t* q_base = W + blk_base * 96;
    const uint8_t* m_base = W + ((uint64_t)128 * out_dim * nb) * 96 + blk_base * 14;
    uint32_t total_sub = nb << 3;

    for (uint32_t base = 0; base < count; base += 4) {
        uint32_t n_tile = count - base;
        if (n_tile > 4) n_tile = 4;
        uint32_t toks[4], slots[4];
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t k = 0; k < n_tile; k++) {
            toks[k] = pair_tok[off + base + k];
            slots[k] = pair_slot[off + base + k];
        }
        for (uint32_t s = sub_lane; s < total_sub; s += 8) {
            uint32_t b = s >> 3;
            uint32_t ib32 = s & 7;
            const uint8_t* qp = q_base + (uint64_t)b * 96;
            const uint8_t* mp = m_base + (uint64_t)b * 14;
            uint16_t d_u16;
            __builtin_memcpy(&d_u16, mp, 2);
            float d = fp16_to_f32(d_u16);
            uint8_t sc_byte = mp[10 + (ib32 >> 1)];
            float db = d * (float)(1 + 2 * ((ib32 & 1) ? (sc_byte >> 4) : (sc_byte & 0xF)));
            const uint8_t* qs = qp + ib32 * 8;
            const uint8_t qh = mp[2 + ib32];
            const uint8_t* signs = qp + 64 + ib32 * 4;
            float bacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int h = 0; h < 2; h++) {
                float w[16];
                for (int ll = 0; ll < 2; ll++) {
                    int l = h * 2 + ll;
                    uint32_t g1 = iq3s_grid[qs[2*l+0] | (((uint32_t)qh << (8 - 2*l)) & 256)];
                    uint32_t g2 = iq3s_grid[qs[2*l+1] | (((uint32_t)qh << (7 - 2*l)) & 256)];
                    uint8_t sg = signs[l];
                    for (int j = 0; j < 4; j++) {
                        w[ll*8+j+0] = (float)((g1 >> (8*j)) & 0xFF) * ((sg & kmask_iq2xs[j+0]) ? -1.0f : 1.0f);
                        w[ll*8+j+4] = (float)((g2 >> (8*j)) & 0xFF) * ((sg & kmask_iq2xs[j+4]) ? -1.0f : 1.0f);
                    }
                }
                for (uint32_t k = 0; k < n_tile; k++) {
                    const float4* x4 = (const float4*)(x_all + (uint64_t)toks[k] * in_dim + (s << 5) + h * 16);
                    float4 xv0 = x4[0], xv1 = x4[1], xv2 = x4[2], xv3 = x4[3];
                    bacc[k] += w[0]*xv0.x + w[1]*xv0.y + w[2]*xv0.z + w[3]*xv0.w
                             + w[4]*xv1.x + w[5]*xv1.y + w[6]*xv1.z + w[7]*xv1.w
                             + w[8]*xv2.x + w[9]*xv2.y + w[10]*xv2.z + w[11]*xv2.w
                             + w[12]*xv3.x + w[13]*xv3.y + w[14]*xv3.z + w[15]*xv3.w;
                }
            }
            for (uint32_t k = 0; k < n_tile; k++) acc[k] += db * bacc[k];
        }
        for (uint32_t k = 0; k < n_tile; k++) {
            float res = subwave8_sum(acc[k]);
            if (sub_lane == 0) y_all[((uint64_t)toks[k] * 8 + slots[k]) * out_dim + row] = res;
        }
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_grouped_m4_iq3_xxs(const uint8_t* __restrict__ W, const float* __restrict__ x_all,
                            const uint32_t* __restrict__ exp_counts, const uint32_t* __restrict__ exp_offsets,
                            const uint32_t* __restrict__ pair_tok, const uint32_t* __restrict__ pair_slot,
                            float* __restrict__ y_all, uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    if (row >= out_dim) return;

    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 8;
    uint64_t blk_base = ((uint64_t)exp_id * out_dim + row) * nb;
    const uint8_t* q_base = W + blk_base * 96;
    const uint16_t* d_base = (const uint16_t*)(W + ((uint64_t)128 * out_dim * nb) * 96) + blk_base;
    uint32_t total_sub = nb << 3;

    for (uint32_t base = 0; base < count; base += 4) {
        uint32_t n_tile = count - base;
        if (n_tile > 4) n_tile = 4;
        uint32_t toks[4], slots[4];
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t k = 0; k < n_tile; k++) {
            toks[k] = pair_tok[off + base + k];
            slots[k] = pair_slot[off + base + k];
        }
        for (uint32_t s = sub_lane; s < total_sub; s += 8) {
            uint32_t b = s >> 3;
            uint32_t ib32 = s & 7;
            float d = fp16_to_f32(d_base[b]);
            const uint8_t* qp = q_base + (uint64_t)b * 96;
            const uint8_t* qs = qp + ib32 * 8;
            const uint8_t* ss = qp + 64 + ib32 * 4;
            uint32_t aux32 = (uint32_t)ss[0] | ((uint32_t)ss[1] << 8) | ((uint32_t)ss[2] << 16) | ((uint32_t)ss[3] << 24);
            float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            float bacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int h = 0; h < 2; h++) {
                float w[16];
                for (int ll = 0; ll < 2; ll++) {
                    int l = h * 2 + ll;
                    uint8_t sg = ksigns_iq2xs[(aux32 >> (7*l)) & 127];
                    uint32_t g1 = iq3xxs_grid[qs[2*l+0]];
                    uint32_t g2 = iq3xxs_grid[qs[2*l+1]];
                    for (int j = 0; j < 4; j++) {
                        w[ll*8+j+0] = (float)((g1 >> (8*j)) & 0xFF) * ((sg & kmask_iq2xs[j+0]) ? -1.0f : 1.0f);
                        w[ll*8+j+4] = (float)((g2 >> (8*j)) & 0xFF) * ((sg & kmask_iq2xs[j+4]) ? -1.0f : 1.0f);
                    }
                }
                for (uint32_t k = 0; k < n_tile; k++) {
                    const float4* x4 = (const float4*)(x_all + (uint64_t)toks[k] * in_dim + (s << 5) + h * 16);
                    float4 xv0 = x4[0], xv1 = x4[1], xv2 = x4[2], xv3 = x4[3];
                    bacc[k] += w[0]*xv0.x + w[1]*xv0.y + w[2]*xv0.z + w[3]*xv0.w
                             + w[4]*xv1.x + w[5]*xv1.y + w[6]*xv1.z + w[7]*xv1.w
                             + w[8]*xv2.x + w[9]*xv2.y + w[10]*xv2.z + w[11]*xv2.w
                             + w[12]*xv3.x + w[13]*xv3.y + w[14]*xv3.z + w[15]*xv3.w;
                }
            }
            for (uint32_t k = 0; k < n_tile; k++) acc[k] += db * bacc[k];
        }
        for (uint32_t k = 0; k < n_tile; k++) {
            float res = subwave8_sum(acc[k]);
            if (sub_lane == 0) y_all[((uint64_t)toks[k] * 8 + slots[k]) * out_dim + row] = res;
        }
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_grouped_m4_q5_0(const uint8_t* __restrict__ W, const float* __restrict__ x_all,
                         const uint32_t* __restrict__ exp_counts, const uint32_t* __restrict__ exp_offsets,
                         const uint32_t* __restrict__ pair_tok, const uint32_t* __restrict__ pair_slot,
                         float* __restrict__ y_all, uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 3;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 64 + (tid >> 2);
    if (row >= out_dim) return;

    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 5;
    uint64_t blk_base = ((uint64_t)exp_id * out_dim + row) * nb;
    const uint4* q_base = (const uint4*)(W + blk_base * 16);
    const uint8_t* m_base = W + ((uint64_t)128 * out_dim * nb) * 16 + blk_base * 6;

    for (uint32_t base = 0; base < count; base += 4) {
        uint32_t n_tile = count - base;
        if (n_tile > 4) n_tile = 4;
        uint32_t toks[4], slots[4];
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t k = 0; k < n_tile; k++) {
            toks[k] = pair_tok[off + base + k];
            slots[k] = pair_slot[off + base + k];
        }
        for (uint32_t b = sub_lane; b < nb; b += 4) {
            const uint8_t* mp = m_base + (uint64_t)b * 6;
            uint16_t d_u16;
            __builtin_memcpy(&d_u16, mp, 2);
            float d = fp16_to_f32(d_u16);
            uint32_t qh;
            __builtin_memcpy(&qh, mp + 2, 4);
            uint4 qv = q_base[b];
            uint32_t qws[4] = { qv.x, qv.y, qv.z, qv.w };
            float bacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float w_hi[16];
            for (int j = 0; j < 4; j++) {
                uint32_t qw = qws[j];
                uint32_t j4 = j * 4;
                float w0 = (float)((int)((qw & 0x0F) | (((qh >> (j4 + 0)) & 1) << 4)) - 16);
                float w1 = (float)((int)(((qw >> 8) & 0x0F) | (((qh >> (j4 + 1)) & 1) << 4)) - 16);
                float w2 = (float)((int)(((qw >> 16) & 0x0F) | (((qh >> (j4 + 2)) & 1) << 4)) - 16);
                float w3 = (float)((int)(((qw >> 24) & 0x0F) | (((qh >> (j4 + 3)) & 1) << 4)) - 16);
                w_hi[j4+0] = (float)((int)(((qw >> 4) & 0x0F) | (((qh >> (j4 + 16)) & 1) << 4)) - 16);
                w_hi[j4+1] = (float)((int)(((qw >> 12) & 0x0F) | (((qh >> (j4 + 17)) & 1) << 4)) - 16);
                w_hi[j4+2] = (float)((int)(((qw >> 20) & 0x0F) | (((qh >> (j4 + 18)) & 1) << 4)) - 16);
                w_hi[j4+3] = (float)((int)((qw >> 28) | (((qh >> (j4 + 19)) & 1) << 4)) - 16);
                for (uint32_t k = 0; k < n_tile; k++) {
                    const float4* x4 = (const float4*)(x_all + ((uint64_t)toks[k] * 8 + slots[k]) * in_dim + (b << 5));
                    float4 xv0 = x4[j];
                    bacc[k] += w0 * xv0.x + w1 * xv0.y + w2 * xv0.z + w3 * xv0.w;
                }
            }
            for (uint32_t k = 0; k < n_tile; k++) {
                const float4* x4 = (const float4*)(x_all + ((uint64_t)toks[k] * 8 + slots[k]) * in_dim + (b << 5) + 16);
                float4 xv0 = x4[0], xv1 = x4[1], xv2 = x4[2], xv3 = x4[3];
                bacc[k] += w_hi[0]*xv0.x + w_hi[1]*xv0.y + w_hi[2]*xv0.z + w_hi[3]*xv0.w
                         + w_hi[4]*xv1.x + w_hi[5]*xv1.y + w_hi[6]*xv1.z + w_hi[7]*xv1.w
                         + w_hi[8]*xv2.x + w_hi[9]*xv2.y + w_hi[10]*xv2.z + w_hi[11]*xv2.w
                         + w_hi[12]*xv3.x + w_hi[13]*xv3.y + w_hi[14]*xv3.z + w_hi[15]*xv3.w;
            }
            for (uint32_t k = 0; k < n_tile; k++) acc[k] += d * bacc[k];
        }
        for (uint32_t k = 0; k < n_tile; k++) {
            float res = subwave4_sum(acc[k]);
            if (sub_lane == 0) y_all[((uint64_t)toks[k] * 8 + slots[k]) * out_dim + row] = res;
        }
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_grouped_m4_iq4_nl(const uint8_t* __restrict__ W, const float* __restrict__ x_all,
                           const uint32_t* __restrict__ exp_counts, const uint32_t* __restrict__ exp_offsets,
                           const uint32_t* __restrict__ pair_tok, const uint32_t* __restrict__ pair_slot,
                           float* __restrict__ y_all, uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 3;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 64 + (tid >> 2);
    if (row >= out_dim) return;

    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 5;
    uint64_t blk_base = ((uint64_t)exp_id * out_dim + row) * nb;
    const uint4* q_base = (const uint4*)(W + blk_base * 16);
    const uint16_t* d_base = (const uint16_t*)(W + ((uint64_t)128 * out_dim * nb) * 16) + blk_base;

    for (uint32_t base = 0; base < count; base += 4) {
        uint32_t n_tile = count - base;
        if (n_tile > 4) n_tile = 4;
        uint32_t toks[4], slots[4];
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t k = 0; k < n_tile; k++) {
            toks[k] = pair_tok[off + base + k];
            slots[k] = pair_slot[off + base + k];
        }
        for (uint32_t b = sub_lane; b < nb; b += 4) {
            float d = fp16_to_f32(d_base[b]);
            uint4 qv = q_base[b];
            uint32_t qws[4] = { qv.x, qv.y, qv.z, qv.w };
            float bacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float w_hi[16];
            for (int j = 0; j < 4; j++) {
                uint32_t qw = qws[j];
                uint32_t j4 = j * 4;
                float w0 = (float)kvalues_iq4nl[qw & 0x0F];
                float w1 = (float)kvalues_iq4nl[(qw >> 8) & 0x0F];
                float w2 = (float)kvalues_iq4nl[(qw >> 16) & 0x0F];
                float w3 = (float)kvalues_iq4nl[(qw >> 24) & 0x0F];
                w_hi[j4+0] = (float)kvalues_iq4nl[(qw >> 4) & 0x0F];
                w_hi[j4+1] = (float)kvalues_iq4nl[(qw >> 12) & 0x0F];
                w_hi[j4+2] = (float)kvalues_iq4nl[(qw >> 20) & 0x0F];
                w_hi[j4+3] = (float)kvalues_iq4nl[qw >> 28];
                for (uint32_t k = 0; k < n_tile; k++) {
                    const float4* x4 = (const float4*)(x_all + ((uint64_t)toks[k] * 8 + slots[k]) * in_dim + (b << 5));
                    float4 xv0 = x4[j];
                    bacc[k] += w0 * xv0.x + w1 * xv0.y + w2 * xv0.z + w3 * xv0.w;
                }
            }
            for (uint32_t k = 0; k < n_tile; k++) {
                const float4* x4 = (const float4*)(x_all + ((uint64_t)toks[k] * 8 + slots[k]) * in_dim + (b << 5) + 16);
                float4 xv0 = x4[0], xv1 = x4[1], xv2 = x4[2], xv3 = x4[3];
                bacc[k] += w_hi[0]*xv0.x + w_hi[1]*xv0.y + w_hi[2]*xv0.z + w_hi[3]*xv0.w
                         + w_hi[4]*xv1.x + w_hi[5]*xv1.y + w_hi[6]*xv1.z + w_hi[7]*xv1.w
                         + w_hi[8]*xv2.x + w_hi[9]*xv2.y + w_hi[10]*xv2.z + w_hi[11]*xv2.w
                         + w_hi[12]*xv3.x + w_hi[13]*xv3.y + w_hi[14]*xv3.z + w_hi[15]*xv3.w;
            }
            for (uint32_t k = 0; k < n_tile; k++) acc[k] += d * bacc[k];
        }
        for (uint32_t k = 0; k < n_tile; k++) {
            float res = subwave4_sum(acc[k]);
            if (sub_lane == 0) y_all[((uint64_t)toks[k] * 8 + slots[k]) * out_dim + row] = res;
        }
    }
}

// M4.1: Wave64 (2x subwave32) In-place FWHT-128 Rotation for q4rot KV cache
// Grid: (ceil(n_vecs / 2), 1, 1), Block: (64, 1, 1)
static inline float bpermute_sub32(uint32_t tid_base, uint32_t target_lane, float val) {
    union { float f; int i; } u;
    u.f = val;
    u.i = __builtin_amdgcn_ds_bpermute((int)((tid_base | target_lane) << 2), u.i);
    return u.f;
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void fwht128_f32(float* __restrict__ X, uint32_t n_vecs) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t vid = __builtin_amdgcn_workgroup_id_x() * 2 + (tid >> 5);
    if (vid >= n_vecs) return;
    uint32_t tid_base = tid & 32;
    uint32_t lane = tid & 31;
    float* xp = X + (uint64_t)vid * 128 + lane * 4;
    float4 v = *(const float4*)xp;
    float a0 = v.x + v.y, a1 = v.x - v.y;
    float a2 = v.z + v.w, a3 = v.z - v.w;
    float b0 = a0 + a2, b2 = a0 - a2;
    float b1 = a1 + a3, b3 = a1 - a3;
    for (uint32_t s = 1; s <= 16; s <<= 1) {
        float p0 = bpermute_sub32(tid_base, lane ^ s, b0);
        float p1 = bpermute_sub32(tid_base, lane ^ s, b1);
        float p2 = bpermute_sub32(tid_base, lane ^ s, b2);
        float p3 = bpermute_sub32(tid_base, lane ^ s, b3);
        if (lane & s) {
            b0 = p0 - b0; b1 = p1 - b1; b2 = p2 - b2; b3 = p3 - b3;
        } else {
            b0 = b0 + p0; b1 = b1 + p1; b2 = b2 + p2; b3 = b3 + p3;
        }
    }
    const float inv_sqrt128 = 0.08838834764831844f;
    *(float4*)xp = (float4){ b0 * inv_sqrt128, b1 * inv_sqrt128, b2 * inv_sqrt128, b3 * inv_sqrt128 };
}

// ============================================================================
// M=8 Single-Pass Q8_1 + sudot4 Grouped MoE Kernels (<= 56 VGPRs, 0 double reads)
// ============================================================================
static inline int32_t pack_signed_iq3(uint32_t g, uint32_t sg) {
    int32_t v0 = (int32_t)(g & 0xFFu);        if (sg & 1u) v0 = -v0;
    int32_t v1 = (int32_t)((g >> 8) & 0xFFu); if (sg & 2u) v1 = -v1;
    int32_t v2 = (int32_t)((g >> 16) & 0xFFu);if (sg & 4u) v2 = -v2;
    int32_t v3 = (int32_t)((g >> 24) & 0xFFu);if (sg & 8u) v3 = -v3;
    return (v0 & 0xFF) | ((v1 & 0xFF) << 8) | ((v2 & 0xFF) << 16) | (v3 << 24);
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_grouped_m8_iq3_s_q8_1(const uint8_t* __restrict__ W, const block_q8_1_exact* __restrict__ x_q8,
                               const uint32_t* __restrict__ exp_counts, const uint32_t* __restrict__ exp_offsets,
                               const uint32_t* __restrict__ pair_tok, const uint32_t* __restrict__ pair_slot,
                               float* __restrict__ y_all, uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    if (row >= out_dim) return;

    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 8;
    uint64_t blk_base = ((uint64_t)exp_id * out_dim + row) * nb;
    const uint8_t* q_base = W + blk_base * 96;
    const uint8_t* m_base = W + ((uint64_t)128 * out_dim * nb) * 96 + blk_base * 14;
    uint32_t total_sub = nb << 3;

    uint32_t n_tile = count > 8 ? 8 : count;
    uint32_t ts[4] = {0, 0, 0, 0};
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint32_t k = 0; k < n_tile; k++) {
        uint32_t v = pair_tok[off + k] | (pair_slot[off + k] << 8);
        ts[k >> 1] |= v << ((k & 1) * 16);
    }
    for (uint32_t s = sub_lane; s < total_sub; s += 8) {
        uint32_t b = s >> 3;
        uint32_t ib32 = s & 7;
        const uint8_t* qp = q_base + (uint64_t)b * 96;
        const uint8_t* mp = m_base + (uint64_t)b * 14;
        uint16_t d_u16;
        __builtin_memcpy(&d_u16, mp, 2);
        float d = fp16_to_f32(d_u16);
        uint8_t sc_byte = mp[10 + (ib32 >> 1)];
        float db = d * (float)(1 + 2 * ((ib32 & 1) ? (sc_byte >> 4) : (sc_byte & 0xF)));
        const uint8_t* qs = qp + ib32 * 8;
        const uint8_t qh = mp[2 + ib32];
        const uint8_t* signs = qp + 64 + ib32 * 4;
        int32_t w[8];
        #pragma unroll
        for (int l = 0; l < 4; l++) {
            uint32_t g1 = iq3s_grid[qs[2*l+0] | (((uint32_t)qh << (8 - 2*l)) & 256)];
            uint32_t g2 = iq3s_grid[qs[2*l+1] | (((uint32_t)qh << (7 - 2*l)) & 256)];
            uint8_t sg = signs[l];
            w[2*l+0] = pack_signed_iq3(g1, sg & 0xFu);
            w[2*l+1] = pack_signed_iq3(g2, sg >> 4);
        }
        #pragma unroll 1
        for (uint32_t k = 0; k < n_tile; k++) {
            uint32_t tok = (ts[k >> 1] >> ((k & 1) * 16)) & 0xFFu;
            const block_q8_1_exact* xb = x_q8 + ((uint64_t)tok * nb + b) * 8 + ib32;
            const int32_t* x4 = (const int32_t*)xb->qs;
            int32_t idot = 0;
            idot = __builtin_amdgcn_sudot4(1, w[0], 1, x4[0], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, w[1], 1, x4[1], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, w[2], 1, x4[2], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, w[3], 1, x4[3], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, w[4], 1, x4[4], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, w[5], 1, x4[5], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, w[6], 1, x4[6], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, w[7], 1, x4[7], idot, 0);
            acc[k] += (db * xb->d) * (float)idot;
        }
    }
    for (uint32_t k = 0; k < n_tile; k++) {
        float res = subwave8_sum(acc[k]);
        uint32_t p = (ts[k >> 1] >> ((k & 1) * 16)) & 0xFFFFu;
        if (sub_lane == 0) y_all[((uint64_t)(p & 0xFFu) * 8 + (p >> 8)) * out_dim + row] = res;
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_grouped_m8_iq3_xxs_q8_1(const uint8_t* __restrict__ W, const block_q8_1_exact* __restrict__ x_q8,
                                 const uint32_t* __restrict__ exp_counts, const uint32_t* __restrict__ exp_offsets,
                                 const uint32_t* __restrict__ pair_tok, const uint32_t* __restrict__ pair_slot,
                                 float* __restrict__ y_all, uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    if (row >= out_dim) return;

    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 8;
    uint64_t blk_base = ((uint64_t)exp_id * out_dim + row) * nb;
    const uint8_t* q_base = W + blk_base * 96;
    const uint16_t* d_base = (const uint16_t*)(W + ((uint64_t)128 * out_dim * nb) * 96) + blk_base;
    uint32_t total_sub = nb << 3;

    uint32_t n_tile = count > 8 ? 8 : count;
    uint32_t ts[4] = {0, 0, 0, 0};
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint32_t k = 0; k < n_tile; k++) {
        uint32_t v = pair_tok[off + k] | (pair_slot[off + k] << 8);
        ts[k >> 1] |= v << ((k & 1) * 16);
    }
    for (uint32_t s = sub_lane; s < total_sub; s += 8) {
        uint32_t b = s >> 3;
        uint32_t ib32 = s & 7;
        float d = fp16_to_f32(d_base[b]);
        const uint8_t* qp = q_base + (uint64_t)b * 96;
        const uint8_t* qs = qp + ib32 * 8;
        const uint8_t* ss = qp + 64 + ib32 * 4;
        uint32_t aux32 = (uint32_t)ss[0] | ((uint32_t)ss[1] << 8) | ((uint32_t)ss[2] << 16) | ((uint32_t)ss[3] << 24);
        float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        int32_t w[8];
        #pragma unroll
        for (int l = 0; l < 4; l++) {
            uint8_t sg = ksigns_iq2xs[(aux32 >> (7*l)) & 127];
            uint32_t g1 = iq3xxs_grid[qs[2*l+0]];
            uint32_t g2 = iq3xxs_grid[qs[2*l+1]];
            w[2*l+0] = pack_signed_iq3(g1, sg & 0xFu);
            w[2*l+1] = pack_signed_iq3(g2, sg >> 4);
        }
        #pragma unroll 1
        for (uint32_t k = 0; k < n_tile; k++) {
            uint32_t tok = (ts[k >> 1] >> ((k & 1) * 16)) & 0xFFu;
            const block_q8_1_exact* xb = x_q8 + ((uint64_t)tok * nb + b) * 8 + ib32;
            const int32_t* x4 = (const int32_t*)xb->qs;
            int32_t idot = 0;
            idot = __builtin_amdgcn_sudot4(1, w[0], 1, x4[0], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, w[1], 1, x4[1], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, w[2], 1, x4[2], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, w[3], 1, x4[3], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, w[4], 1, x4[4], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, w[5], 1, x4[5], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, w[6], 1, x4[6], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, w[7], 1, x4[7], idot, 0);
            acc[k] += (db * xb->d) * (float)idot;
        }
    }
    for (uint32_t k = 0; k < n_tile; k++) {
        float res = subwave8_sum(acc[k]);
        uint32_t p = (ts[k >> 1] >> ((k & 1) * 16)) & 0xFFFFu;
        if (sub_lane == 0) y_all[((uint64_t)(p & 0xFFu) * 8 + (p >> 8)) * out_dim + row] = res;
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_grouped_m8_q5_0_q8_1(const uint8_t* __restrict__ W, const block_q8_1_exact* __restrict__ x_q8,
                              const uint32_t* __restrict__ exp_counts, const uint32_t* __restrict__ exp_offsets,
                              const uint32_t* __restrict__ pair_tok, const uint32_t* __restrict__ pair_slot,
                              float* __restrict__ y_all, uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 3;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 64 + (tid >> 2);
    if (row >= out_dim) return;

    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 5;
    uint64_t blk_base = ((uint64_t)exp_id * out_dim + row) * nb;
    const uint4* q_base = (const uint4*)(W + blk_base * 16);
    const uint8_t* m_base = W + ((uint64_t)128 * out_dim * nb) * 16 + blk_base * 6;

    uint32_t n_tile = count > 8 ? 8 : count;
    uint32_t ts[4] = {0, 0, 0, 0};
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint32_t k = 0; k < n_tile; k++) {
        uint32_t v = pair_tok[off + k] | (pair_slot[off + k] << 8);
        ts[k >> 1] |= v << ((k & 1) * 16);
    }
    for (uint32_t b = sub_lane; b < nb; b += 4) {
        const uint8_t* mp = m_base + (uint64_t)b * 6;
        uint16_t d_u16;
        __builtin_memcpy(&d_u16, mp, 2);
        float d = fp16_to_f32(d_u16);
        uint32_t qh;
        __builtin_memcpy(&qh, mp + 2, 4);
        uint4 qv = q_base[b];
        uint32_t qws[4] = { qv.x, qv.y, qv.z, qv.w };
        int32_t w[8];
        for (int j = 0; j < 4; j++) {
            uint32_t qw = qws[j];
            uint32_t j4 = j * 4;
            uint32_t lo = ((qw & 0x0Fu)        | (((qh >> (j4 + 0)) & 1u) << 4))
                        | ((((qw >> 8) & 0x0Fu) | (((qh >> (j4 + 1)) & 1u) << 4)) << 8)
                        | ((((qw >> 16) & 0x0Fu)| (((qh >> (j4 + 2)) & 1u) << 4)) << 16)
                        | ((((qw >> 24) & 0x0Fu)| (((qh >> (j4 + 3)) & 1u) << 4)) << 24);
            uint32_t hi = (((qw >> 4) & 0x0Fu)  | (((qh >> (j4 + 16)) & 1u) << 4))
                        | ((((qw >> 12) & 0x0Fu)| (((qh >> (j4 + 17)) & 1u) << 4)) << 8)
                        | ((((qw >> 20) & 0x0Fu)| (((qh >> (j4 + 18)) & 1u) << 4)) << 16)
                        | (((qw >> 28)          | (((qh >> (j4 + 19)) & 1u) << 4)) << 24);
            w[j]     = (int32_t)lo;
            w[j + 4] = (int32_t)hi;
        }
        #pragma unroll 1
        for (uint32_t k = 0; k < n_tile; k++) {
            uint32_t p = (ts[k >> 1] >> ((k & 1) * 16)) & 0xFFFFu;
            const block_q8_1_exact* xb = x_q8 + ((uint64_t)(p & 0xFFu) * 8 + (p >> 8)) * nb + b;
            const int32_t* x4 = (const int32_t*)xb->qs;
            int32_t idot = 0;
            for (int l = 0; l < 8; l++) {
                idot = __builtin_amdgcn_sudot4(0, w[l], 1, x4[l], idot, 0);
            }
            acc[k] += (d * xb->d) * ((float)idot - 16.0f * (float)xb->sum_q);
        }
    }
    for (uint32_t k = 0; k < n_tile; k++) {
        float res = subwave4_sum(acc[k]);
        uint32_t p = (ts[k >> 1] >> ((k & 1) * 16)) & 0xFFFFu;
        if (sub_lane == 0) y_all[((uint64_t)(p & 0xFFu) * 8 + (p >> 8)) * out_dim + row] = res;
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_grouped_m8_iq4_nl_q8_1(const uint8_t* __restrict__ W, const block_q8_1_exact* __restrict__ x_q8,
                                const uint32_t* __restrict__ exp_counts, const uint32_t* __restrict__ exp_offsets,
                                const uint32_t* __restrict__ pair_tok, const uint32_t* __restrict__ pair_slot,
                                float* __restrict__ y_all, uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 3;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 64 + (tid >> 2);
    if (row >= out_dim) return;

    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 5;
    uint64_t blk_base = ((uint64_t)exp_id * out_dim + row) * nb;
    const uint4* q_base = (const uint4*)(W + blk_base * 16);
    const uint16_t* d_base = (const uint16_t*)(W + ((uint64_t)128 * out_dim * nb) * 16) + blk_base;

    uint32_t n_tile = count > 8 ? 8 : count;
    uint32_t ts[4] = {0, 0, 0, 0};
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint32_t k = 0; k < n_tile; k++) {
        uint32_t v = pair_tok[off + k] | (pair_slot[off + k] << 8);
        ts[k >> 1] |= v << ((k & 1) * 16);
    }
    for (uint32_t b = sub_lane; b < nb; b += 4) {
        float d = fp16_to_f32(d_base[b]);
        uint4 qv = q_base[b];
        uint32_t qws[4] = { qv.x, qv.y, qv.z, qv.w };
        int32_t w[8];
        for (int j = 0; j < 4; j++) {
            uint32_t qw = qws[j];
            uint32_t lo = ((uint32_t)(uint8_t)kvalues_iq4nl[qw & 0x0F])
                        | (((uint32_t)(uint8_t)kvalues_iq4nl[(qw >> 8) & 0x0F]) << 8)
                        | (((uint32_t)(uint8_t)kvalues_iq4nl[(qw >> 16) & 0x0F]) << 16)
                        | (((uint32_t)(uint8_t)kvalues_iq4nl[(qw >> 24) & 0x0F]) << 24);
            uint32_t hi = ((uint32_t)(uint8_t)kvalues_iq4nl[(qw >> 4) & 0x0F])
                        | (((uint32_t)(uint8_t)kvalues_iq4nl[(qw >> 12) & 0x0F]) << 8)
                        | (((uint32_t)(uint8_t)kvalues_iq4nl[(qw >> 20) & 0x0F]) << 16)
                        | (((uint32_t)(uint8_t)kvalues_iq4nl[qw >> 28]) << 24);
            w[j]     = (int32_t)lo;
            w[j + 4] = (int32_t)hi;
        }
        #pragma unroll 1
        for (uint32_t k = 0; k < n_tile; k++) {
            uint32_t p = (ts[k >> 1] >> ((k & 1) * 16)) & 0xFFFFu;
            const block_q8_1_exact* xb = x_q8 + ((uint64_t)(p & 0xFFu) * 8 + (p >> 8)) * nb + b;
            const int32_t* x4 = (const int32_t*)xb->qs;
            int32_t idot = 0;
            for (int l = 0; l < 8; l++) {
                idot = __builtin_amdgcn_sudot4(1, w[l], 1, x4[l], idot, 0);
            }
            acc[k] += (d * xb->d) * (float)idot;
        }
    }
    for (uint32_t k = 0; k < n_tile; k++) {
        float res = subwave4_sum(acc[k]);
        uint32_t p = (ts[k >> 1] >> ((k & 1) * 16)) & 0xFFFFu;
        if (sub_lane == 0) y_all[((uint64_t)(p & 0xFFu) * 8 + (p >> 8)) * out_dim + row] = res;
    }
}

// ============================================================================
// M=8 Q8_1 + sudot4 Dense GEMMs (Q4_K, Q8_0, Q6_K)
// ============================================================================
static inline void gemm_m8_q4_k_q8_1_row(const uint8_t* __restrict__ W, const block_q8_1_exact* __restrict__ x_q8,
                                         float* __restrict__ y, uint32_t M, uint32_t row, uint32_t out_dim,
                                         uint32_t sub_lane, uint32_t in_dim) {
    uint32_t nb = in_dim >> 8;
    uint64_t total_blocks = (uint64_t)out_dim * nb;
    const uint8_t* qp_row = W + ((uint64_t)row * nb) * 128;
    const uint8_t* mp_row = W + total_blocks * 128 + ((uint64_t)row * nb) * 16;
    uint32_t total_sub = nb << 3;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    for (uint32_t s = sub_lane; s < total_sub; s += 8) {
        uint32_t b = s >> 3;
        uint32_t is = s & 7;
        uint4 mv = *(const uint4*)(mp_row + (uint64_t)b * 16);
        float d = fp16_to_f32((uint16_t)(mv.x & 0xFFFFu));
        float dmin = fp16_to_f32((uint16_t)(mv.x >> 16));
        const uint8_t* scales = (const uint8_t*)&mv + 4;
        uint8_t sc, m;
        get_scale_min_k4((int)is, scales, &sc, &m);
        float ds = d * (float)sc;
        float dm = dmin * (float)m;

        uint32_t chunk = is >> 1;
        uint32_t sub = is & 1;
        const uint4* q4 = (const uint4*)(qp_row + (uint64_t)b * 128 + chunk * 32);
        uint4 qv0 = q4[0];
        uint4 qv1 = q4[1];
        uint32_t shift = sub * 4;
        int32_t w0 = (int32_t)((qv0.x >> shift) & 0x0F0F0F0Fu);
        int32_t w1 = (int32_t)((qv0.y >> shift) & 0x0F0F0F0Fu);
        int32_t w2 = (int32_t)((qv0.z >> shift) & 0x0F0F0F0Fu);
        int32_t w3 = (int32_t)((qv0.w >> shift) & 0x0F0F0F0Fu);
        int32_t w4 = (int32_t)((qv1.x >> shift) & 0x0F0F0F0Fu);
        int32_t w5 = (int32_t)((qv1.y >> shift) & 0x0F0F0F0Fu);
        int32_t w6 = (int32_t)((qv1.z >> shift) & 0x0F0F0F0Fu);
        int32_t w7 = (int32_t)((qv1.w >> shift) & 0x0F0F0F0Fu);

        #define K4_ACC_T(t, st) if ((t) < M) { \
            const block_q8_1_exact* xb = x_q8 + ((uint64_t)(t) * nb + b) * 8 + is; \
            const int32_t* x4 = (const int32_t*)xb->qs; \
            int32_t acc_q = 0; \
            acc_q = __builtin_amdgcn_sudot4(0, w0, 1, x4[0], acc_q, 0); \
            acc_q = __builtin_amdgcn_sudot4(0, w1, 1, x4[1], acc_q, 0); \
            acc_q = __builtin_amdgcn_sudot4(0, w2, 1, x4[2], acc_q, 0); \
            acc_q = __builtin_amdgcn_sudot4(0, w3, 1, x4[3], acc_q, 0); \
            acc_q = __builtin_amdgcn_sudot4(0, w4, 1, x4[4], acc_q, 0); \
            acc_q = __builtin_amdgcn_sudot4(0, w5, 1, x4[5], acc_q, 0); \
            acc_q = __builtin_amdgcn_sudot4(0, w6, 1, x4[6], acc_q, 0); \
            acc_q = __builtin_amdgcn_sudot4(0, w7, 1, x4[7], acc_q, 0); \
            (st) += xb->d * (ds * (float)acc_q - dm * (float)xb->sum_q); \
        }
        K4_ACC_T(0, s0); K4_ACC_T(1, s1); K4_ACC_T(2, s2); K4_ACC_T(3, s3);
        K4_ACC_T(4, s4); K4_ACC_T(5, s5); K4_ACC_T(6, s6); K4_ACC_T(7, s7);
        #undef K4_ACC_T
    }
    #define K4_RED_T(t, st) if ((t) < M) { \
        float s = subwave8_sum(st); \
        if (sub_lane == 0) y[(uint64_t)(t) * out_dim + row] = s; \
    }
    K4_RED_T(0, s0); K4_RED_T(1, s1); K4_RED_T(2, s2); K4_RED_T(3, s3);
    K4_RED_T(4, s4); K4_RED_T(5, s5); K4_RED_T(6, s6); K4_RED_T(7, s7);
    #undef K4_RED_T
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_m8_q4_k_q8_1(const uint8_t* __restrict__ W, const block_q8_1_exact* __restrict__ x_q8,
                       float* __restrict__ y, uint32_t M, uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    if (row >= out_dim) return;
    gemm_m8_q4_k_q8_1_row(W, x_q8, y, M, row, out_dim, sub_lane, in_dim);
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_m8_q4_k_qkvr_q8_1(const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Wk,
                            const uint8_t* __restrict__ Wv, const uint8_t* __restrict__ Wr,
                            const block_q8_1_exact* __restrict__ xq, const block_q8_1_exact* __restrict__ xk,
                            const block_q8_1_exact* __restrict__ xv,
                            float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv, float* __restrict__ yr,
                            uint32_t M, uint32_t q_dim, uint32_t kv_dim, uint32_t r_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t grow = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    if (grow < q_dim) {
        gemm_m8_q4_k_q8_1_row(Wq, xq, yq, M, grow, q_dim, sub_lane, in_dim);
    } else if (grow < q_dim + kv_dim) {
        gemm_m8_q4_k_q8_1_row(Wk, xk, yk, M, grow - q_dim, kv_dim, sub_lane, in_dim);
    } else if (grow < q_dim + 2 * kv_dim) {
        gemm_m8_q4_k_q8_1_row(Wv, xv, yv, M, grow - q_dim - kv_dim, kv_dim, sub_lane, in_dim);
    } else if (grow < q_dim + 2 * kv_dim + r_dim) {
        gemm_m8_q4_k_q8_1_row(Wr, xq, yr, M, grow - q_dim - 2 * kv_dim, r_dim, sub_lane, in_dim);
    }
}

static inline void gemm_m8_q8_0_q8_1_row(const block_q8_0* __restrict__ W, const block_q8_1_exact* __restrict__ x_q8,
                                         float* __restrict__ y, uint32_t M, uint32_t row, uint32_t out_dim,
                                         uint32_t sub_lane, uint32_t in_dim) {
    uint32_t nb = in_dim >> 5;
    const block_q8_0* w_row = W + (uint64_t)row * nb;
    float sum[8] = {0,0,0,0,0,0,0,0};
    for (uint32_t b = sub_lane; b < nb; b += 8) {
        float d = fp16_to_f32(w_row[b].d);
        int32_t w[8];
        __builtin_memcpy(w, w_row[b].qs, 32);
        for (uint32_t t = 0; t < M; t++) {
            const block_q8_1_exact* xb = x_q8 + (uint64_t)t * nb + b;
            const int32_t* x4 = (const int32_t*)xb->qs;
            int32_t idot = 0;
            for (int l = 0; l < 8; l++) {
                idot = __builtin_amdgcn_sudot4(1, w[l], 1, x4[l], idot, 0);
            }
            sum[t] += (d * xb->d) * (float)idot;
        }
    }
    for (uint32_t t = 0; t < M; t++) {
        float s = subwave8_sum(sum[t]);
        if (sub_lane == 0) y[(uint64_t)t * out_dim + row] = s;
    }
}



__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_m8_q8_0_q8_1(const block_q8_0* __restrict__ W, const block_q8_1_exact* __restrict__ x_q8,
                       float* __restrict__ y, uint32_t M, uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    if (row >= out_dim) return;
    gemm_m8_q8_0_q8_1_row(W, x_q8, y, M, row, out_dim, sub_lane, in_dim);
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_m8_q8_0_gate_sink_q8_1(const block_q8_0* __restrict__ Wg, const block_q8_0* __restrict__ Ws,
                                 const block_q8_1_exact* __restrict__ x_q8, float* __restrict__ yg, float* __restrict__ ys,
                                 uint32_t M, uint32_t g_dim, uint32_t s_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t grow = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    if (grow < g_dim) {
        gemm_m8_q8_0_q8_1_row(Wg, x_q8, yg, M, grow, g_dim, sub_lane, in_dim);
    } else if (grow < g_dim + s_dim) {
        gemm_m8_q8_0_q8_1_row(Ws, x_q8, ys, M, grow - g_dim, s_dim, sub_lane, in_dim);
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_m8_q6_k_q8_1(const uint8_t* __restrict__ W, const block_q8_1_exact* __restrict__ x_q8,
                       float* __restrict__ y, uint32_t M, uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub_lane = tid & 7;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32 + (tid >> 3);
    if (row >= out_dim) return;

    uint32_t nb = in_dim >> 8;
    uint64_t total_blocks = (uint64_t)out_dim * nb;
    const uint8_t* qp_row = W + ((uint64_t)row * nb) * 208;
    const uint16_t* dp_row = (const uint16_t*)(W + total_blocks * 208) + (uint64_t)row * nb;
    uint32_t total_sub = nb << 3;
    float sum[8] = {0,0,0,0,0,0,0,0};
    for (uint32_t s = sub_lane; s < total_sub; s += 8) {
        uint32_t b = s >> 3;
        uint32_t sub = s & 7;
        uint32_t half_idx = sub >> 2;
        uint32_t qtr = sub & 3;
        float d = fp16_to_f32(dp_row[b]);
        const uint8_t* qp = qp_row + (uint64_t)b * 208;
        const uint8_t* ql = qp + half_idx * 64 + ((qtr & 1) * 32);
        const uint8_t* qh = qp + 128 + half_idx * 32;
        const int8_t* sc = (const int8_t*)(qp + 192 + half_idx * 8 + qtr * 2);
        uint32_t shift_qh = qtr * 2;
        uint32_t shift_ql = (qtr >> 1) * 4;
        float d0 = d * (float)sc[0];
        float d1 = d * (float)sc[1];

        int32_t w[8];
        for (int g = 0; g < 8; g++) {
            int l = g * 4;
            int32_t q0 = (int32_t)(((ql[l+0] >> shift_ql) & 0xF) | (((qh[l+0] >> shift_qh) & 3) << 4)) - 32;
            int32_t q1 = (int32_t)(((ql[l+1] >> shift_ql) & 0xF) | (((qh[l+1] >> shift_qh) & 3) << 4)) - 32;
            int32_t q2 = (int32_t)(((ql[l+2] >> shift_ql) & 0xF) | (((qh[l+2] >> shift_qh) & 3) << 4)) - 32;
            int32_t q3 = (int32_t)(((ql[l+3] >> shift_ql) & 0xF) | (((qh[l+3] >> shift_qh) & 3) << 4)) - 32;
            w[g] = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | (q3 << 24);
        }
        for (uint32_t t = 0; t < M; t++) {
            const block_q8_1_exact* xb = x_q8 + ((uint64_t)t * nb + b) * 8 + sub;
            const int32_t* x4 = (const int32_t*)xb->qs;
            int32_t idot0 = 0, idot1 = 0;
            idot0 = __builtin_amdgcn_sudot4(1, w[0], 1, x4[0], idot0, 0);
            idot0 = __builtin_amdgcn_sudot4(1, w[1], 1, x4[1], idot0, 0);
            idot0 = __builtin_amdgcn_sudot4(1, w[2], 1, x4[2], idot0, 0);
            idot0 = __builtin_amdgcn_sudot4(1, w[3], 1, x4[3], idot0, 0);
            idot1 = __builtin_amdgcn_sudot4(1, w[4], 1, x4[4], idot1, 0);
            idot1 = __builtin_amdgcn_sudot4(1, w[5], 1, x4[5], idot1, 0);
            idot1 = __builtin_amdgcn_sudot4(1, w[6], 1, x4[6], idot1, 0);
            idot1 = __builtin_amdgcn_sudot4(1, w[7], 1, x4[7], idot1, 0);
            sum[t] += xb->d * (d0 * (float)idot0 + d1 * (float)idot1);
        }
    }
    for (uint32_t t = 0; t < M; t++) {
        float s = subwave8_sum(sum[t]);
        if (sub_lane == 0) y[(uint64_t)t * out_dim + row] = s;
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void situ_mul_q8_1_f32(const float* __restrict__ gate_up, block_q8_1_exact* __restrict__ yq,
                       uint32_t ffn_dim, float beta, float lb) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + tid;
    uint32_t k = __builtin_amdgcn_workgroup_id_y();
    if (i >= ffn_dim) return;

    float g = gate_up[(uint64_t)k * (2 * ffn_dim) + i];
    float u = gate_up[(uint64_t)k * (2 * ffn_dim) + ffn_dim + i];
    float sig = 1.0f / (1.0f + __builtin_expf(-g));
    float tg = fast_tanhf(g / beta) * beta;
    float act = tg * sig;
    if (lb > 0.0f) {
        u = fast_tanhf(u / lb) * lb;
    }
    float val = act * u;
    q8_1_store_sub32(val, tid, &yq[(uint64_t)k * (ffn_dim >> 5) + (i >> 5)]);
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void rmsnorm_q8_1_m8_f32(const float* __restrict__ x, const float* __restrict__ w,
                         float* __restrict__ y, block_q8_1_exact* __restrict__ yq,
                         uint32_t dim, float eps) {
    uint32_t row = __builtin_amdgcn_workgroup_id_x();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;

    const float* xr = x + (uint64_t)row * dim;
    float* yr = y ? (y + (uint64_t)row * dim) : (float*)0;
    block_q8_1_exact* yqr = yq + (uint64_t)row * (dim >> 5);

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        float v = xr[i];
        ss += v * v;
    }
    ss = wave64_sum(ss);
    if (lane == 0) lds_red[warp] = ss;
    LDS_BARRIER();
    if (tid == 0) {
        lds_red[0] = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
    }
    LDS_BARRIER();
    float scale = 1.0f / __builtin_sqrtf(lds_red[0] / (float)dim + eps);
    for (uint32_t i = tid; i < dim; i += 256) {
        float val = w ? (xr[i] * scale * w[i]) : (xr[i] * scale);
        if (yr) yr[i] = val;
        q8_1_store_sub32(val, tid, &yqr[i >> 5]);
    }
}

// Fast float4 top-64 + exact full-vocab sum_exp with inline logit_softcap
// Grid: (M, 1, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void topk64_softcap_f32(const float* __restrict__ logits,
                        uint32_t* __restrict__ out_ids,
                        float* __restrict__ out_vals,
                        float* __restrict__ out_sum_exp,
                        const uint32_t* __restrict__ draft_ids,
                        float* __restrict__ out_draft_vals,
                        uint32_t n_vocab,
                        float cap,
                        float inv_temp,
                        uint32_t apply_softcap) {
    uint32_t r = __builtin_amdgcn_workgroup_id_x();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const float* lr = logits + (uint64_t)r * n_vocab;

    float tv[8];
    uint32_t ti[8];
    for (int k = 0; k < 8; k++) {
        tv[k] = -1e30f;
        ti[k] = 0;
    }
    float thresh = -1e30f;

    uint32_t vec_n = n_vocab >> 2;
    const float4* lr4 = (const float4*)lr;
    for (uint32_t vi = tid; vi < vec_n; vi += 256) {
        float4 v4 = lr4[vi];
        float vals[4] = { v4.x, v4.y, v4.z, v4.w };
        for (int j = 0; j < 4; j++) {
            float v = vals[j];
            if (v > thresh) {
                uint32_t idx = (vi << 2) + (uint32_t)j;
                int pos = 7;
                while (pos > 0 && (v > tv[pos - 1] || (v == tv[pos - 1] && idx < ti[pos - 1]))) {
                    tv[pos] = tv[pos - 1];
                    ti[pos] = ti[pos - 1];
                    pos--;
                }
                tv[pos] = v;
                ti[pos] = idx;
                thresh = tv[7];
            }
        }
    }
    for (uint32_t i = (vec_n << 2) + tid; i < n_vocab; i += 256) {
        float v = lr[i];
        if (v > thresh) {
            int pos = 7;
            while (pos > 0 && (v > tv[pos - 1] || (v == tv[pos - 1] && i < ti[pos - 1]))) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                pos--;
            }
            tv[pos] = v;
            ti[pos] = i;
            thresh = tv[7];
        }
    }

    // Extract top-64 across WG
    int head = 0;
    float max_sc = -1e30f;
    for (int k = 0; k < 64; k++) {
        lds_v[tid] = (head < 8) ? tv[head] : -1e30f;
        lds_i[tid] = (head < 8) ? ti[head] : 0;
        LDS_BARRIER();
        for (uint32_t s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                float ov = lds_v[tid + s];
                uint32_t oi = lds_i[tid + s];
                if (ov > lds_v[tid] || (ov == lds_v[tid] && oi < lds_i[tid])) {
                    lds_v[tid] = ov;
                    lds_i[tid] = oi;
                }
            }
            LDS_BARRIER();
        }
        uint32_t win_id = lds_i[0];
        float win_raw = lds_v[0];
        float win_sc = apply_softcap ? (fast_tanhf(win_raw / cap) * cap) : win_raw;
        if (k == 0) max_sc = win_sc;
        if (tid == 0) {
            out_ids[r * 64 + k] = win_id;
            out_vals[r * 64 + k] = win_sc;
        }
        if (head < 8 && ti[head] == win_id) head++;
        LDS_BARRIER();
    }

    // Exact full-vocab sum_exp for lossless probabilities
    float local_sum = 0.0f;
    if (inv_temp > 0.0f) {
        for (uint32_t vi = tid; vi < vec_n; vi += 256) {
            float4 v4 = lr4[vi];
            float v0 = apply_softcap ? (fast_tanhf(v4.x / cap) * cap) : v4.x;
            float v1 = apply_softcap ? (fast_tanhf(v4.y / cap) * cap) : v4.y;
            float v2 = apply_softcap ? (fast_tanhf(v4.z / cap) * cap) : v4.z;
            float v3 = apply_softcap ? (fast_tanhf(v4.w / cap) * cap) : v4.w;
            local_sum += __builtin_expf((v0 - max_sc) * inv_temp);
            local_sum += __builtin_expf((v1 - max_sc) * inv_temp);
            local_sum += __builtin_expf((v2 - max_sc) * inv_temp);
            local_sum += __builtin_expf((v3 - max_sc) * inv_temp);
        }
        for (uint32_t i = (vec_n << 2) + tid; i < n_vocab; i += 256) {
            float v = lr[i];
            float vs = apply_softcap ? (fast_tanhf(v / cap) * cap) : v;
            local_sum += __builtin_expf((vs - max_sc) * inv_temp);
        }
    } else {
        local_sum = 1.0f;
    }
    lds_v[tid] = local_sum;
    LDS_BARRIER();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (tid < s) lds_v[tid] += lds_v[tid + s];
        LDS_BARRIER();
    }
    if (tid == 0) {
        out_sum_exp[r] = lds_v[0];
        if (draft_ids && out_draft_vals) {
            uint32_t did = draft_ids[r];
            float dv = (did < n_vocab) ? lr[did] : -1e30f;
            out_draft_vals[r] = (apply_softcap && did < n_vocab) ? (fast_tanhf(dv / cap) * cap) : dv;
        }
    }
}

// Batched Split-KV FlashDecoding over Q4_0 KV cache for M <= 8
// Grid: (n_head_kv, n_splits, M), Block: (64, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void attn_rel_split_m_q4_0(const float* __restrict__ Q,
                            const uint8_t* __restrict__ K_cache,
                            const uint8_t* __restrict__ V_cache,
                            const float* __restrict__ R,
                            const float* __restrict__ rel_bias,
                            float* __restrict__ split_out,
                            const uint32_t* __restrict__ pos_ptr,
                            uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
                            uint32_t capacity, uint32_t window,
                            uint32_t n_rel, uint32_t n_extent, float qk_scale, uint32_t n_splits) {
    uint32_t kv_h = __builtin_amdgcn_workgroup_id_x();
    uint32_t split_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t m = __builtin_amdgcn_workgroup_id_z();
    uint32_t lane = __builtin_amdgcn_workitem_id_x();
    uint32_t gqa = n_head / n_head_kv;
    uint32_t h_base = kv_h * gqa;
    uint32_t pos = (*pos_ptr) + m;

    uint32_t start = (pos + 1 > window) ? (pos + 1 - window) : 0;
    uint32_t total_len = pos + 1 - start;
    uint32_t chunk = (total_len + n_splits - 1) / n_splits;
    uint32_t t_beg = start + split_id * chunk;
    uint32_t t_end = t_beg + chunk;
    if (t_end > pos + 1) t_end = pos + 1;

    uint32_t out_stride = head_dim + 2;
    uint64_t split_m_base = (uint64_t)m * n_splits * n_head * out_stride;
    if (t_beg >= t_end) {
        for (uint32_t g = 0; g < gqa; g++) {
            float* so = split_out + split_m_base + (uint64_t)(split_id * n_head + h_base + g) * out_stride;
            so[lane] = 0.0f;
            so[lane + 64] = 0.0f;
            if (lane == 0) {
                so[head_dim] = -1e30f;
                so[head_dim + 1] = 0.0f;
            }
        }
        return;
    }

    float q0[3], q1[3], rh[3];
    float m_i[3], l_i[3], acc0[3], acc1[3];
    for (uint32_t g = 0; g < gqa; g++) {
        uint32_t h = h_base + g;
        const float* qh = Q + ((uint64_t)m * n_head + h) * head_dim;
        q0[g] = qh[lane];
        q1[g] = qh[lane + 64];
        rh[g] = (lane < n_rel) ? R[((uint64_t)m * n_head + h) * n_rel + lane] : 0.0f;
        m_i[g] = -1e30f;
        l_i[g] = 0.0f;
        acc0[g] = 0.0f;
        acc1[g] = 0.0f;
    }

    uint32_t nb_per_head = head_dim >> 5;
    uint32_t nb_row = n_head_kv * nb_per_head;
    uint64_t d_plane_off = (uint64_t)capacity * nb_row * 16;
    const uint16_t* k_d_base = (const uint16_t*)(K_cache + d_plane_off);
    const uint16_t* v_d_base = (const uint16_t*)(V_cache + d_plane_off);
    uint32_t b0 = lane >> 5;
    uint32_t b1 = 2 + (lane >> 5);
    uint32_t byte_idx = lane & 15;
    uint32_t shift = ((lane >> 4) & 1) * 4;

    for (uint32_t t = t_beg; t < t_end; t++) {
        uint32_t slot = t & (capacity - 1);
        uint64_t kb_off = (uint64_t)slot * nb_row + (uint64_t)kv_h * nb_per_head;
        uint2 kd = *(const uint2*)(k_d_base + kb_off);
        uint2 vd = *(const uint2*)(v_d_base + kb_off);
        float kd0 = fp16_to_f32((lane < 32) ? (uint16_t)(kd.x & 0xFFFFu) : (uint16_t)(kd.x >> 16));
        float kd1 = fp16_to_f32((lane < 32) ? (uint16_t)(kd.y & 0xFFFFu) : (uint16_t)(kd.y >> 16));
        float vd0 = fp16_to_f32((lane < 32) ? (uint16_t)(vd.x & 0xFFFFu) : (uint16_t)(vd.x >> 16));
        float vd1 = fp16_to_f32((lane < 32) ? (uint16_t)(vd.y & 0xFFFFu) : (uint16_t)(vd.y >> 16));
        const uint8_t* kq = K_cache + kb_off * 16;
        const uint8_t* vq = V_cache + kb_off * 16;
        float k0 = kd0 * (float)((int)((kq[(uint64_t)b0 * 16 + byte_idx] >> shift) & 0xF) - 8);
        float k1 = kd1 * (float)((int)((kq[(uint64_t)b1 * 16 + byte_idx] >> shift) & 0xF) - 8);
        float v0 = vd0 * (float)((int)((vq[(uint64_t)b0 * 16 + byte_idx] >> shift) & 0xF) - 8);
        float v1 = vd1 * (float)((int)((vq[(uint64_t)b1 * 16 + byte_idx] >> shift) & 0xF) - 8);

        uint32_t dist = pos - t;
        float rb_w = (dist < n_extent && lane < n_rel) ? rel_bias[(uint64_t)dist * n_rel + lane] : 0.0f;

        for (uint32_t g = 0; g < gqa; g++) {
            float qk = wave64_sum(q0[g] * k0 + q1[g] * k1) * qk_scale;
            float rel_b = 0.0f;
            if (dist < n_extent) {
                union { float f; int i; } u;
                u.f = subwave16_sum(rb_w * rh[g]);
                u.i = __builtin_amdgcn_readfirstlane(u.i);
                rel_b = u.f;
            }
            float score = qk + rel_b;
            float m_new = score > m_i[g] ? score : m_i[g];
            float alpha = (l_i[g] > 0.0f) ? __builtin_expf(m_i[g] - m_new) : 0.0f;
            float p = __builtin_expf(score - m_new);
            l_i[g] = l_i[g] * alpha + p;
            acc0[g] = acc0[g] * alpha + p * v0;
            acc1[g] = acc1[g] * alpha + p * v1;
            m_i[g] = m_new;
        }
    }

    for (uint32_t g = 0; g < gqa; g++) {
        float* so = split_out + split_m_base + (uint64_t)(split_id * n_head + h_base + g) * out_stride;
        so[lane] = acc0[g];
        so[lane + 64] = acc1[g];
        if (lane == 0) {
            so[head_dim] = m_i[g];
            so[head_dim + 1] = l_i[g];
        }
    }
}

// Batched Log-Sum-Exp Combine for M <= 8
// Grid: (n_head, M, 1), Block: (64, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void attn_rel_combine_m_f32(const float* __restrict__ split_out,
                            const float* __restrict__ sinks,
                            float* __restrict__ out,
                            uint32_t n_head, uint32_t head_dim, uint32_t n_splits) {
    uint32_t h = __builtin_amdgcn_workgroup_id_x();
    uint32_t m = __builtin_amdgcn_workgroup_id_y();
    uint32_t lane = __builtin_amdgcn_workitem_id_x();
    uint32_t out_stride = head_dim + 2;
    uint64_t split_m_base = (uint64_t)m * n_splits * n_head * out_stride;

    float m_tot = sinks[(uint64_t)m * n_head + h];
    float l_tot = 1.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint32_t s = 0; s < n_splits; s++) {
        const float* so = split_out + split_m_base + (uint64_t)(s * n_head + h) * out_stride;
        float m_s = so[head_dim];
        float l_s = so[head_dim + 1];
        if (l_s > 0.0f) {
            float m_new = m_s > m_tot ? m_s : m_tot;
            float alpha = __builtin_expf(m_tot - m_new);
            float beta = __builtin_expf(m_s - m_new);
            l_tot = l_tot * alpha + l_s * beta;
            acc0 = acc0 * alpha + so[lane] * beta;
            acc1 = acc1 * alpha + so[lane + 64] * beta;
            m_tot = m_new;
        }
    }

    float inv_l = 1.0f / l_tot;
    float* oh = out + ((uint64_t)m * n_head + h) * head_dim;
    oh[lane]      = acc0 * inv_l;
    oh[lane + 64] = acc1 * inv_l;
}

// Batched Split-KV FlashDecoding over FP16 SWA KV cache for M <= 8
// Grid: (n_head_kv, n_splits, M), Block: (64, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void attn_rel_split_m_f16(const float* __restrict__ Q,
                          const uint16_t* __restrict__ K_cache,
                          const uint16_t* __restrict__ V_cache,
                          const float* __restrict__ R,
                          const float* __restrict__ rel_bias,
                          float* __restrict__ split_out,
                          const uint32_t* __restrict__ pos_ptr,
                          uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
                          uint32_t capacity, uint32_t window,
                          uint32_t n_rel, uint32_t n_extent, float qk_scale, uint32_t n_splits) {
    uint32_t kv_h = __builtin_amdgcn_workgroup_id_x();
    uint32_t split_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t m = __builtin_amdgcn_workgroup_id_z();
    uint32_t lane = __builtin_amdgcn_workitem_id_x();
    uint32_t gqa = n_head / n_head_kv;
    uint32_t h_base = kv_h * gqa;
    uint32_t pos = (*pos_ptr) + m;

    uint32_t start = (pos + 1 > window) ? (pos + 1 - window) : 0;
    uint32_t total_len = pos + 1 - start;
    uint32_t chunk = (total_len + n_splits - 1) / n_splits;
    uint32_t t_beg = start + split_id * chunk;
    uint32_t t_end = t_beg + chunk;
    if (t_end > pos + 1) t_end = pos + 1;

    uint32_t out_stride = head_dim + 2;
    uint64_t split_m_base = (uint64_t)m * n_splits * n_head * out_stride;
    if (t_beg >= t_end) {
        for (uint32_t g = 0; g < gqa; g++) {
            float* so = split_out + split_m_base + (uint64_t)(split_id * n_head + h_base + g) * out_stride;
            so[lane] = 0.0f;
            so[lane + 64] = 0.0f;
            if (lane == 0) {
                so[head_dim] = -1e30f;
                so[head_dim + 1] = 0.0f;
            }
        }
        return;
    }

    float q0[3], q1[3], rh[3];
    float m_i[3], l_i[3], acc0[3], acc1[3];
    for (uint32_t g = 0; g < gqa; g++) {
        uint32_t h = h_base + g;
        const float* qh = Q + ((uint64_t)m * n_head + h) * head_dim;
        q0[g] = qh[lane];
        q1[g] = qh[lane + 64];
        rh[g] = (lane < n_rel) ? R[((uint64_t)m * n_head + h) * n_rel + lane] : 0.0f;
        m_i[g] = -1e30f;
        l_i[g] = 0.0f;
        acc0[g] = 0.0f;
        acc1[g] = 0.0f;
    }

    uint32_t kv_stride = n_head_kv * head_dim;
    for (uint32_t t = t_beg; t < t_end; t++) {
        uint32_t slot = t & (capacity - 1);
        uint64_t k_off = (uint64_t)slot * kv_stride + (uint64_t)kv_h * head_dim;
        float k0 = fp16_to_f32(K_cache[k_off + lane]);
        float k1 = fp16_to_f32(K_cache[k_off + lane + 64]);
        float v0 = fp16_to_f32(V_cache[k_off + lane]);
        float v1 = fp16_to_f32(V_cache[k_off + lane + 64]);

        uint32_t dist = pos - t;
        float rb_w = (dist < n_extent && lane < n_rel) ? rel_bias[(uint64_t)dist * n_rel + lane] : 0.0f;

        for (uint32_t g = 0; g < gqa; g++) {
            float qk = wave64_sum(q0[g] * k0 + q1[g] * k1) * qk_scale;
            float rel_b = 0.0f;
            if (dist < n_extent) {
                union { float f; int i; } u;
                u.f = subwave16_sum(rb_w * rh[g]);
                u.i = __builtin_amdgcn_readfirstlane(u.i);
                rel_b = u.f;
            }
            float score = qk + rel_b;
            float m_new = score > m_i[g] ? score : m_i[g];
            float alpha = (l_i[g] > 0.0f) ? __builtin_expf(m_i[g] - m_new) : 0.0f;
            float p = __builtin_expf(score - m_new);
            l_i[g] = l_i[g] * alpha + p;
            acc0[g] = acc0[g] * alpha + p * v0;
            acc1[g] = acc1[g] * alpha + p * v1;
            m_i[g] = m_new;
        }
    }

    for (uint32_t g = 0; g < gqa; g++) {
        float* so = split_out + split_m_base + (uint64_t)(split_id * n_head + h_base + g) * out_stride;
        so[lane] = acc0[g];
        so[lane + 64] = acc1[g];
        if (lane == 0) {
            so[head_dim] = m_i[g];
            so[head_dim + 1] = l_i[g];
        }
    }
}

// ============================================================================
// P1.1: 3-Pass Multi-WG <0.10 ms GPU Top-K / Min-P / Top-P / Rejection Sampler
// ============================================================================

typedef struct __attribute__((aligned(8))) {
    float temp;
    float inv_temp;
    float min_p;
    float top_p;
    uint32_t top_k;
    float repeat_penalty;
    uint32_t repeat_last_n;
    uint32_t n_recent;
    uint64_t rng_seed;
    uint64_t rng_counter;
    uint32_t n_drafts;
    uint32_t apply_softcap;
    float softcap;
    uint32_t _pad0;
    uint32_t drafts[8];
    float draft_probs[8];
    uint32_t recent_tokens[64];
} SampleCfg;

typedef struct {
    uint32_t n_accept;
    uint32_t tokens[8];
} SampleOut;

static __attribute__((address_space(3), loader_uninitialized)) float lds_samp_v[512];
static __attribute__((address_space(3), loader_uninitialized)) uint32_t lds_samp_i[512];
static __attribute__((address_space(3), loader_uninitialized)) float lds_samp_p[512];

static inline float philox_f32(uint64_t seed, uint64_t counter) {
    uint64_t z = seed ^ (counter * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (float)(uint32_t)(z >> 40) * (1.0f / 16777216.0f);
}

// Pass 1: Grid (32, M, 1), Block (256, 1, 1) -> find max_raw per WG across 32 CUs
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void sample_max_pass1_f32(const float* __restrict__ logits,
                          float* __restrict__ wg_max,
                          uint32_t* __restrict__ cand_cnt,
                          uint32_t n_vocab) {
    uint32_t wg = __builtin_amdgcn_workgroup_id_x();
    uint32_t row = __builtin_amdgcn_workgroup_id_y();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;

    const float* lr = logits + (uint64_t)row * n_vocab;
    const float4* lr4 = (const float4*)lr;
    uint32_t vec_n = n_vocab >> 2;

    float mx = -1e30f;
    for (uint32_t vi = wg * 256 + tid; vi < vec_n; vi += 32u * 256u) {
        float4 v4 = lr4[vi];
        mx = __builtin_fmaxf(mx, __builtin_fmaxf(__builtin_fmaxf(v4.x, v4.y), __builtin_fmaxf(v4.z, v4.w)));
    }
    if (wg == 31u) {
        for (uint32_t i = (vec_n << 2) + tid; i < n_vocab; i += 256u) {
            mx = __builtin_fmaxf(mx, lr[i]);
        }
    }
    mx = wave64_max(mx);
    if (lane == 0) lds_red[warp] = mx;
    LDS_BARRIER();
    if (tid == 0) {
        float m = __builtin_fmaxf(__builtin_fmaxf(lds_red[0], lds_red[1]), __builtin_fmaxf(lds_red[2], lds_red[3]));
        wg_max[row * 32u + wg] = m;
        if (wg == 0u) cand_cnt[row] = 0u;
    }
}

// Pass 2: Grid (32, M, 1), Block (256, 1, 1) -> min_p raw threshold filter (or fallback top-16/WG)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void sample_filter_pass2_f32(const float* __restrict__ logits,
                             const float* __restrict__ wg_max,
                             uint32_t* __restrict__ cand_ids,
                             float* __restrict__ cand_vals,
                             uint32_t* __restrict__ cand_cnt,
                             const SampleCfg* __restrict__ cfg,
                             uint32_t n_vocab) {
    uint32_t wg = __builtin_amdgcn_workgroup_id_x();
    uint32_t row = __builtin_amdgcn_workgroup_id_y();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();

    if (tid < 32u) {
        lds_samp_v[tid] = wg_max[row * 32u + tid];
    }
    LDS_BARRIER();
    if (tid == 0) {
        float m = -1e30f;
        for (uint32_t i = 0; i < 32u; i++) m = __builtin_fmaxf(m, lds_samp_v[i]);
        lds_samp_v[0] = m;
    }
    LDS_BARRIER();
    float max_raw = lds_samp_v[0];

    float cap = cfg->softcap;
    float max_sc = cfg->apply_softcap ? (cap * fast_tanhf(max_raw / cap)) : max_raw;

    int use_minp_fast = (cfg->min_p > 0.0f && cfg->min_p < 1.0f && cfg->temp > 0.0f && cfg->repeat_penalty == 1.0f);
    float raw_thresh = -1e30f;
    if (use_minp_fast) {
        float sc_thresh = max_sc + cfg->temp * __builtin_logf(cfg->min_p);
        if (cfg->apply_softcap) {
            if (sc_thresh <= -cap + 0.01f) {
                use_minp_fast = 0;
            } else {
                float r = sc_thresh / cap;
                if (r > 0.99999f) r = 0.99999f;
                if (r < -0.99999f) r = -0.99999f;
                raw_thresh = cap * 0.5f * __builtin_logf((1.0f + r) / (1.0f - r));
            }
        } else {
            raw_thresh = sc_thresh;
        }
    }

    const float* lr = logits + (uint64_t)row * n_vocab;
    const float4* lr4 = (const float4*)lr;
    uint32_t vec_n = n_vocab >> 2;

    if (use_minp_fast) {
        for (uint32_t vi = wg * 256u + tid; vi < vec_n; vi += 32u * 256u) {
            float4 v4 = lr4[vi];
            uint32_t base = vi << 2;
            if (v4.x >= raw_thresh) {
                uint32_t pos = __scoped_atomic_fetch_add(&cand_cnt[row], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                if (pos < 512u) { cand_ids[row * 512u + pos] = base; cand_vals[row * 512u + pos] = v4.x; }
            }
            if (v4.y >= raw_thresh) {
                uint32_t pos = __scoped_atomic_fetch_add(&cand_cnt[row], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                if (pos < 512u) { cand_ids[row * 512u + pos] = base + 1u; cand_vals[row * 512u + pos] = v4.y; }
            }
            if (v4.z >= raw_thresh) {
                uint32_t pos = __scoped_atomic_fetch_add(&cand_cnt[row], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                if (pos < 512u) { cand_ids[row * 512u + pos] = base + 2u; cand_vals[row * 512u + pos] = v4.z; }
            }
            if (v4.w >= raw_thresh) {
                uint32_t pos = __scoped_atomic_fetch_add(&cand_cnt[row], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                if (pos < 512u) { cand_ids[row * 512u + pos] = base + 3u; cand_vals[row * 512u + pos] = v4.w; }
            }
        }
        if (wg == 31u) {
            for (uint32_t i = (vec_n << 2) + tid; i < n_vocab; i += 256u) {
                float v = lr[i];
                if (v >= raw_thresh) {
                    uint32_t pos = __scoped_atomic_fetch_add(&cand_cnt[row], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                    if (pos < 512u) { cand_ids[row * 512u + pos] = i; cand_vals[row * 512u + pos] = v; }
                }
            }
        }
        return;
    }

    // Fallback: extract top-16 per WG -> 512 candidates total
    float tv[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
    uint32_t ti[4] = { 0, 0, 0, 0 };
    float thresh = -1e30f;
    for (uint32_t vi = wg * 256u + tid; vi < vec_n; vi += 32u * 256u) {
        float4 v4 = lr4[vi];
        float vals[4] = { v4.x, v4.y, v4.z, v4.w };
        for (int j = 0; j < 4; j++) {
            float v = vals[j];
            if (v > thresh) {
                uint32_t idx = (vi << 2) + (uint32_t)j;
                int p = 3;
                while (p > 0 && (v > tv[p - 1] || (v == tv[p - 1] && idx < ti[p - 1]))) {
                    tv[p] = tv[p - 1]; ti[p] = ti[p - 1]; p--;
                }
                tv[p] = v; ti[p] = idx; thresh = tv[3];
            }
        }
    }
    if (wg == 31u) {
        for (uint32_t i = (vec_n << 2) + tid; i < n_vocab; i += 256u) {
            float v = lr[i];
            if (v > thresh) {
                int p = 3;
                while (p > 0 && (v > tv[p - 1] || (v == tv[p - 1] && i < ti[p - 1]))) {
                    tv[p] = tv[p - 1]; ti[p] = ti[p - 1]; p--;
                }
                tv[p] = v; ti[p] = i; thresh = tv[3];
            }
        }
    }
    int head = 0;
    for (int k = 0; k < 16; k++) {
        lds_samp_v[tid] = (head < 4) ? tv[head] : -1e30f;
        lds_samp_i[tid] = (head < 4) ? ti[head] : 0u;
        LDS_BARRIER();
        for (uint32_t s = 128u; s > 0u; s >>= 1) {
            if (tid < s) {
                float ov = lds_samp_v[tid + s];
                uint32_t oi = lds_samp_i[tid + s];
                if (ov > lds_samp_v[tid] || (ov == lds_samp_v[tid] && oi < lds_samp_i[tid])) {
                    lds_samp_v[tid] = ov; lds_samp_i[tid] = oi;
                }
            }
            LDS_BARRIER();
        }
        uint32_t win_id = lds_samp_i[0];
        float win_v = lds_samp_v[0];
        if (tid == 0) {
            cand_ids[row * 512u + wg * 16u + (uint32_t)k] = win_id;
            cand_vals[row * 512u + wg * 16u + (uint32_t)k] = win_v;
        }
        if (head < 4 && ti[head] == win_id) head++;
        LDS_BARRIER();
    }
    if (wg == 0u && tid == 0u) cand_cnt[row] = 512u;
}

// Pass 3: Grid (1, 1, 1), Block (256, 1, 1) -> repeat_penalty, softcap, min_p, top_k, top_p, Philox rejection sampling
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void sample_reduce_pass3_f32(const uint32_t* __restrict__ cand_ids,
                             const float* __restrict__ cand_vals,
                             const uint32_t* __restrict__ cand_cnt,
                             const SampleCfg* __restrict__ cfg,
                             SampleOut* __restrict__ out) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t M = (cfg->n_drafts > 0u) ? (cfg->n_drafts + 1u) : 1u;

    for (uint32_t m = 0; m < M; m++) {
        uint32_t cnt = cand_cnt[m];
        if (cnt > 512u) cnt = 512u;
        for (uint32_t i = tid; i < cnt; i += 256u) {
            uint32_t id = cand_ids[m * 512u + i];
            float raw = cand_vals[m * 512u + i];
            float v = cfg->apply_softcap ? (cfg->softcap * fast_tanhf(raw / cfg->softcap)) : raw;
            if (cfg->repeat_penalty != 1.0f && cfg->repeat_last_n > 0u) {
                int found = 0;
                for (uint32_t r = 0; r < cfg->n_recent; r++) {
                    if (cfg->recent_tokens[r] == id) { found = 1; break; }
                }
                if (!found && m > 0u) {
                    for (uint32_t d = 0; d < m; d++) {
                        if (cfg->drafts[d] == id) { found = 1; break; }
                    }
                }
                if (found) {
                    v = (v > 0.0f) ? (v / cfg->repeat_penalty) : (v * cfg->repeat_penalty);
                }
            }
            lds_samp_i[i] = id;
            lds_samp_v[i] = v;
        }
        LDS_BARRIER();

        if (tid == 0u) {
            if (cnt == 0u) {
                out->n_accept = m;
                out->tokens[0] = 0u;
                lds_samp_i[511] = 1u;
            } else if (cfg->temp <= 0.0f) {
                uint32_t best_id = lds_samp_i[0];
                float best_v = lds_samp_v[0];
                for (uint32_t i = 1u; i < cnt; i++) {
                    if (lds_samp_v[i] > best_v || (lds_samp_v[i] == best_v && lds_samp_i[i] < best_id)) {
                        best_v = lds_samp_v[i];
                        best_id = lds_samp_i[i];
                    }
                }
                if (cfg->n_drafts > 0u && m < cfg->n_drafts) {
                    if (best_id == cfg->drafts[m]) {
                        lds_samp_i[511] = 0u;
                    } else {
                        out->n_accept = m;
                        out->tokens[0] = best_id;
                        lds_samp_i[511] = 1u;
                    }
                } else {
                    out->n_accept = cfg->n_drafts;
                    out->tokens[0] = best_id;
                    lds_samp_i[511] = 1u;
                }
            } else {
                float max_v = lds_samp_v[0];
                for (uint32_t i = 1u; i < cnt; i++) {
                    if (lds_samp_v[i] > max_v) max_v = lds_samp_v[i];
                }
                float min_p_thresh = (cfg->min_p > 0.0f && cfg->min_p < 1.0f)
                    ? (max_v + cfg->temp * __builtin_logf(cfg->min_p))
                    : -1e30f;

                uint32_t surv = 0u;
                for (uint32_t i = 0u; i < cnt; i++) {
                    float v = lds_samp_v[i];
                    if (v >= min_p_thresh) {
                        lds_samp_i[surv] = lds_samp_i[i];
                        lds_samp_p[surv] = __builtin_expf((v - max_v) * cfg->inv_temp);
                        surv++;
                    }
                }
                if (surv == 0u) {
                    lds_samp_p[0] = 1.0f;
                    surv = 1u;
                }
                // Insertion sort descending by probability
                for (uint32_t i = 1u; i < surv; i++) {
                    float kp = lds_samp_p[i];
                    uint32_t ki = lds_samp_i[i];
                    int j = (int)i - 1;
                    while (j >= 0 && (lds_samp_p[j] < kp || (lds_samp_p[j] == kp && lds_samp_i[j] > ki))) {
                        lds_samp_p[j + 1] = lds_samp_p[j];
                        lds_samp_i[j + 1] = lds_samp_i[j];
                        j--;
                    }
                    lds_samp_p[j + 1] = kp;
                    lds_samp_i[j + 1] = ki;
                }
                if (cfg->top_k > 0u && surv > cfg->top_k) surv = cfg->top_k;
                float surv_sum = 0.0f;
                for (uint32_t i = 0u; i < surv; i++) surv_sum += lds_samp_p[i];
                if (cfg->top_p > 0.0f && cfg->top_p < 1.0f && surv_sum > 0.0f) {
                    float cutoff = cfg->top_p * surv_sum;
                    float cum = 0.0f;
                    uint32_t keep = 0u;
                    for (uint32_t i = 0u; i < surv; i++) {
                        cum += lds_samp_p[i];
                        keep = i + 1u;
                        if (cum >= cutoff) break;
                    }
                    surv = keep > 0u ? keep : 1u;
                }
                float norm_sum = 0.0f;
                for (uint32_t i = 0u; i < surv; i++) norm_sum += lds_samp_p[i];
                float inv_sum = (norm_sum > 0.0f) ? (1.0f / norm_sum) : 1.0f;
                for (uint32_t i = 0u; i < surv; i++) lds_samp_p[i] *= inv_sum;

                if (cfg->n_drafts > 0u && m < cfg->n_drafts) {
                    uint32_t d_tok = cfg->drafts[m];
                    float q_m = cfg->draft_probs[m];
                    if (q_m <= 0.0f) q_m = 1e-6f;
                    float p_d = 0.0f;
                    int d_idx = -1;
                    for (uint32_t i = 0u; i < surv; i++) {
                        if (lds_samp_i[i] == d_tok) {
                            p_d = lds_samp_p[i];
                            d_idx = (int)i;
                            break;
                        }
                    }
                    float u = philox_f32(cfg->rng_seed, cfg->rng_counter + m);
                    if (u * q_m < p_d) {
                        lds_samp_i[511] = 0u; // accepted
                    } else {
                        if (d_idx >= 0) {
                            float rem = p_d - q_m;
                            lds_samp_p[d_idx] = (rem > 0.0f) ? rem : 0.0f;
                        }
                        float rem_sum = 0.0f;
                        for (uint32_t i = 0u; i < surv; i++) rem_sum += lds_samp_p[i];
                        uint32_t rep_tok = d_tok;
                        if (rem_sum > 0.0f) {
                            float u2 = philox_f32(cfg->rng_seed, cfg->rng_counter + cfg->n_drafts);
                            float target = u2 * rem_sum;
                            float acc = 0.0f;
                            rep_tok = lds_samp_i[surv - 1u];
                            for (uint32_t i = 0u; i < surv; i++) {
                                acc += lds_samp_p[i];
                                if (target <= acc) { rep_tok = lds_samp_i[i]; break; }
                            }
                        }
                        out->n_accept = m;
                        out->tokens[0] = rep_tok;
                        lds_samp_i[511] = 1u; // rejected -> done
                    }
                } else {
                    float u = philox_f32(cfg->rng_seed, cfg->rng_counter + (cfg->n_drafts > 0u ? cfg->n_drafts : 0u));
                    float acc = 0.0f;
                    uint32_t tok = lds_samp_i[surv - 1u];
                    for (uint32_t i = 0u; i < surv; i++) {
                        acc += lds_samp_p[i];
                        if (u <= acc) { tok = lds_samp_i[i]; break; }
                    }
                    out->n_accept = cfg->n_drafts;
                    out->tokens[0] = tok;
                    lds_samp_i[511] = 1u;
                }
            }
        }
        LDS_BARRIER();
        if (lds_samp_i[511] != 0u) return;
    }
}







