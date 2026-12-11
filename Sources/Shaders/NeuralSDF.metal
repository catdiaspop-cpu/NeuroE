#include <metal_stdlib>
#include "SharedTypes.h"
using namespace metal;

// ============================================================================
// 1. ACTIVATION FUNCTIONS (sharp_smooth vs ReLU) & DERIVATIVES
// ============================================================================

inline half sharp_smooth_h(half x) {
    x = clamp(x, -64.0h, 64.0h);
    half w = 2.0h * abs(2.0h * fract(0.25h * x + 0.25h) - 1.0h) - 1.0h;
    return fma(w, fma(-0.5h, abs(w), 1.5h), fma(-0.25h, abs(w), 0.1h * x));
}

inline float sharp_smooth_f(float x) {
    x = clamp(x, -64.0f, 64.0f);
    float t = 0.25f * x + 0.25f;
    float f = t - floor(t);
    float w = 2.0f * abs(2.0f * f - 1.0f) - 1.0f;
    return w * (1.5f - 0.5f * abs(w)) - 0.25f * abs(w) + 0.1f * x;
}

inline float sharp_smooth_grad_f(float x) {
    if (x < -64.0f || x > 64.0f) return 0.1f;
    float t = 0.25f * x + 0.25f;
    float f = t - floor(t);
    float u = 2.0f * f - 1.0f;
    float w = 2.0f * abs(u) - 1.0f;
    float sgn_u = (u >= 0.0f) ? 1.0f : -1.0f;
    float dw_dx = 0.5f * sgn_u;
    float sgn_w = (w >= 0.0f) ? 1.0f : -1.0f;
    float df_dw = 1.5f - 1.5f * (w * w) - 0.25f * sgn_w;
    return df_dw * dw_dx + 0.1f;
}

inline half relu_h(half x) {
    return max(0.0h, x);
}

inline float relu_f(float x) {
    return max(0.0f, x);
}

inline float relu_grad_f(float x) {
    return (x > 0.0f) ? 1.0f : 0.0f;
}

// ============================================================================
// 2. HIGH-DETAIL ANALYTICAL REFERENCE SDF (Target Master-Blocks)
// ============================================================================

inline float sdBox(float3 p, float3 b) {
    float3 q = abs(p) - b;
    return length(max(q, 0.0f)) + min(max(q.x, max(q.y, q.z)), 0.0f);
}

inline float sdRoundBox(float3 p, float3 b, float r) {
    float3 q = abs(p) - b + r;
    return length(max(q, 0.0f)) + min(max(q.x, max(q.y, q.z)), 0.0f) - r;
}

inline float sdTorus(float3 p, float2 t) {
    float2 q = float2(length(p.xz) - t.x, p.y);
    return length(q) - t.y;
}

inline float sdOctahedron(float3 p, float s) {
    p = abs(p);
    return (p.x + p.y + p.z - s) * 0.57735027f;
}

float evaluateTargetMasterSDF(float3 p, float latent) {
    // 1. Stepped architectural plinth with sharp 45-deg chamfer
    float baseBox = sdBox(p - float3(0.0f, -0.42f, 0.0f), float3(0.72f, 0.16f, 0.72f));
    float chamfer = sdOctahedron(p - float3(0.0f, -0.42f, 0.0f), 1.18f);
    float d = max(baseBox, chamfer);

    // 2. Upper crown & fluted corner pillars
    float upperCrown = sdBox(p - float3(0.0f, 0.44f, 0.0f), float3(0.68f, 0.12f, 0.68f));
    d = min(d, upperCrown);

    float3 qPillar = float3(abs(p.x) - 0.46f, p.y, abs(p.z) - 0.46f);
    float pillars = sdBox(qPillar, float3(0.14f, 0.48f, 0.14f));
    float grooves = sin(p.y * 22.0f) * 0.015f + cos((abs(p.x) + abs(p.z)) * 28.0f) * 0.012f;
    pillars += grooves;
    d = min(d, pillars);

    // 3. Central core modulated by latentCode (-1: Gear Torus, 0: Hollow Box, +1: Crystal Monolith)
    float coreTorus = sdTorus(p.xzy, float2(0.34f, 0.11f));
    float coreCrystal = sdOctahedron(p, 0.52f);
    float coreBox = sdRoundBox(p, float3(0.36f, 0.36f, 0.36f), 0.05f);

    float wGear = clamp(-latent, 0.0f, 1.0f);
    float wCryst = clamp(latent, 0.0f, 1.0f);
    float wMid = 1.0f - abs(latent);

    float core = coreTorus * wGear + coreBox * wMid + coreCrystal * wCryst;
    d = min(d, core);

    // 4. Spherical & cross-arch CSG cutouts
    float sphereCut = length(p) - (0.30f + 0.06f * latent);
    d = max(d, -sphereCut);

    float archX = length(float2(p.y + 0.05f, p.z)) - 0.22f;
    float archZ = length(float2(p.y + 0.05f, p.x)) - 0.22f;
    d = max(d, -min(archX, archZ));

    return d;
}

// ============================================================================
// 3. BATCHED FP16 NEURAL MLP EVALUATION (Threadgroup-Cached Weights)
// ============================================================================

inline half evaluateNeuralMLP_Cached(
    half3 localPos,
    half latent,
    threadgroup const half* tgWeights,
    int hiddenSize,
    int actType
) {
    // Offsets inside tgWeights (1249 halfs = 2498 bytes, fits easily in 32KB threadgroup memory):
    // w1: 0, b1: 128, w2: 160, b2: 1184, w3: 1216, b3: 1248
    half h1[MAX_HIDDEN];
    half4 inp = half4(localPos.x, localPos.y, localPos.z, latent);

    for (int i = 0; i < hiddenSize; ++i) {
        int base = i * 4;
        half4 w = half4(tgWeights[base], tgWeights[base + 1], tgWeights[base + 2], tgWeights[base + 3]);
        half z = dot(inp, w) + tgWeights[128 + i];
        h1[i] = (actType == 0) ? sharp_smooth_h(z) : relu_h(z);
    }

    half outVal = tgWeights[1248];
    for (int i = 0; i < hiddenSize; ++i) {
        half z = tgWeights[1184 + i];
        int rowOffset = 160 + i * MAX_HIDDEN;
        for (int j = 0; j < hiddenSize; ++j) {
            z = fma(h1[j], tgWeights[rowOffset + j], z);
        }
        half a2 = (actType == 0) ? sharp_smooth_h(z) : relu_h(z);
        outVal = fma(a2, tgWeights[1216 + i], outVal);
    }

    return outVal;
}

// ============================================================================
// 4. BATCH BAKE KERNEL: Evaluates 331,776 points in 1 pass into 3D Texture Array
// ============================================================================

kernel void bakeNeuralToVoxelCache(
    texture2d_array<half, access::write> voxelAtlas [[texture(0)]],
    device const half* globalWeights [[buffer(0)]],
    constant BakeParams& params [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    // Load weights into 32KB threadgroup memory once per threadgroup
    threadgroup half tgWeights[WEIGHT_COUNT];
    for (uint idx = tid; idx < WEIGHT_COUNT; idx += 64) {
        tgWeights[idx] = globalWeights[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint res = uint(params.voxelRes);
    if (gid.x >= res || gid.y >= res || gid.z >= res) return;

    // Normalized [-1, 1]^3 coordinate
    float3 uvw = (float3(gid) + 0.5f) / float(res);
    float3 localP = uvw * 2.0f - 1.0f;

    half dist = evaluateNeuralMLP_Cached(
        half3(localP),
        half(params.latentCode),
        tgWeights,
        params.hiddenSize,
        params.activationType
    );

    // Pack 3D volume (X, Y, Z) into 2D texture array slice: slice = archetypeIndex * res + Z
    uint slice = uint(params.archetypeIndex) * res + gid.z;
    voxelAtlas.write(half4(dist, 0.0h, 0.0h, 1.0h), gid.xy, slice);
}

// Hardware-accelerated trilinear lookup from baked neural 3D volume
inline float sampleNeuralVoxelCache(
    float3 localP,
    int archetypeIndex,
    int voxelRes,
    texture2d_array<half, access::sample> voxelAtlas
) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float3 uvw = clamp(localP * 0.5f + 0.5f, 0.005f, 0.995f);

    float zFloat = uvw.z * float(voxelRes) - 0.5f;
    int z0 = clamp(int(floor(zFloat)), 0, voxelRes - 1);
    int z1 = clamp(z0 + 1, 0, voxelRes - 1);
    float fz = fract(max(zFloat, 0.0f));

    uint baseSlice = uint(archetypeIndex * voxelRes);
    half d0 = voxelAtlas.sample(s, uvw.xy, baseSlice + uint(z0)).r;
    half d1 = voxelAtlas.sample(s, uvw.xy, baseSlice + uint(z1)).r;
    return float(mix(d0, d1, half(fz)));
}

// ============================================================================
// 5. FAST 60 FPS SCENE EVALUATION & COMPUTE RENDERER
// ============================================================================

struct HitInfo {
    float dist;
    int matID;
};

inline float3 rotateY(float3 p, float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return float3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
}

HitInfo mapScene(
    float3 p,
    constant RenderUniforms& u,
    constant InstanceData* instances,
    texture2d_array<half, access::sample> voxelAtlas
) {
    HitInfo res;
    float tile = max(abs(fract(p.x * 0.5f + 0.5f) - 0.5f), abs(fract(p.z * 0.5f + 0.5f) - 0.5f));
    float groove = smoothstep(0.47f, 0.50f, tile) * 0.012f;
    res.dist = p.y + 1.15f + groove;
    res.matID = 0;

    for (int i = 0; i < u.instanceCount; ++i) {
        InstanceData inst = instances[i];
        float3 rel = (p - inst.position) / inst.scale;

        float boundDist = length(max(abs(rel) - float3(0.92f), 0.0f));
        if (boundDist * inst.scale > res.dist + 0.03f) {
            continue;
        }

        float3 localP = rotateY(rel, inst.rotY);
        float dObj = 0.0f;

        if (boundDist > 0.01f) {
            dObj = boundDist + 0.015f;
        } else if (u.renderMode == 0) {
            dObj = evaluateTargetMasterSDF(localP, inst.latentCode);
        } else {
            float rawD = sampleNeuralVoxelCache(localP, inst.archetypeIndex, u.voxelRes, voxelAtlas);
            dObj = clamp(rawD, -0.5f, 0.5f) * 0.92f;
        }

        dObj *= inst.scale;
        if (dObj < res.dist) {
            res.dist = dObj;
            res.matID = inst.materialID;
        }
    }

    return res;
}

float3 calcNormal(
    float3 p,
    constant RenderUniforms& u,
    constant InstanceData* instances,
    texture2d_array<half, access::sample> voxelAtlas
) {
    const float2 e = float2(0.004f, -0.004f);
    return normalize(
        e.xyy * mapScene(p + e.xyy, u, instances, voxelAtlas).dist +
        e.yyx * mapScene(p + e.yyx, u, instances, voxelAtlas).dist +
        e.yxy * mapScene(p + e.yxy, u, instances, voxelAtlas).dist +
        e.xxx * mapScene(p + e.xxx, u, instances, voxelAtlas).dist
    );
}

float calcSoftShadow(
    float3 ro, float3 rd,
    constant RenderUniforms& u,
    constant InstanceData* instances,
    texture2d_array<half, access::sample> voxelAtlas
) {
    float res = 1.0f;
    float t = 0.04f;
    for (int i = 0; i < 14; ++i) {
        float h = mapScene(ro + rd * t, u, instances, voxelAtlas).dist;
        res = min(res, 12.0f * h / t);
        t += clamp(h, 0.04f, 0.45f);
        if (res < 0.01f || t > 7.5f) break;
    }
    return clamp(res, 0.0f, 1.0f);
}

float calcRadianceAO(
    float3 pos, float3 nor,
    constant RenderUniforms& u,
    constant InstanceData* instances,
    texture2d_array<half, access::sample> voxelAtlas
) {
    float occ = 0.0f;
    float sca = 1.0f;
    for (int i = 1; i <= 3; ++i) {
        float hr = 0.04f + 0.12f * float(i);
        float dd = mapScene(pos + nor * hr, u, instances, voxelAtlas).dist;
        occ += (hr - dd) * sca;
        sca *= 0.7f;
    }
    return clamp(1.0f - 2.3f * occ, 0.0f, 1.0f);
}

kernel void renderNeuralScene(
    texture2d<half, access::write> outTex [[texture(0)]],
    texture2d_array<half, access::sample> voxelAtlas [[texture(1)]],
    constant RenderUniforms& u [[buffer(0)]],
    constant InstanceData* instances [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= uint(u.resolution.x) || gid.y >= uint(u.resolution.y)) return;

    float2 uv = (float2(gid) - 0.5f * u.resolution) / u.resolution.y;
    uv.y = -uv.y;

    float3 target = float3(0.0f, -0.15f, 0.0f);
    float3 ro = target + float3(
        u.cameraDist * cos(u.cameraPitch) * sin(u.cameraYaw),
        u.cameraDist * sin(u.cameraPitch),
        u.cameraDist * cos(u.cameraPitch) * cos(u.cameraYaw)
    );
    float3 forward = normalize(target - ro);
    float3 right = normalize(cross(forward, float3(0.0f, 1.0f, 0.0f)));
    float3 up = cross(right, forward);
    float3 rd = normalize(forward * 1.45f + right * uv.x + up * uv.y);

    float t = 0.05f;
    HitInfo hit;
    bool didHit = false;
    for (int i = 0; i < 52; ++i) {
        float3 p = ro + rd * t;
        hit = mapScene(p, u, instances, voxelAtlas);
        if (hit.dist < 0.0025f * t) {
            didHit = true;
            break;
        }
        t += hit.dist;
        if (t > 18.0f) break;
    }

    float3 sunDir = normalize(float3(cos(u.sunAngle) * 0.85f, 0.65f, sin(u.sunAngle) * 0.85f));
    float sunAmt = max(dot(rd, sunDir), 0.0f);
    float3 skyCol = mix(float3(0.09f, 0.12f, 0.18f), float3(0.28f, 0.42f, 0.62f), clamp(rd.y * 1.5f + 0.3f, 0.0f, 1.0f));
    skyCol += float3(1.0f, 0.85f, 0.65f) * pow(sunAmt, 32.0f) * 0.65f;

    float3 col = skyCol;

    if (didHit) {
        float3 p = ro + rd * t;
        float3 n = calcNormal(p, u, instances, voxelAtlas);
        float3 v = -rd;

        float3 albedo;
        float roughness;
        float metallic;

        if (hit.matID == 0) {
            float checker = fmod(floor(p.x) + floor(p.z), 2.0f);
            albedo = mix(float3(0.11f, 0.12f, 0.14f), float3(0.16f, 0.17f, 0.20f), abs(checker));
            roughness = 0.45f;
            metallic = 0.1f;
        } else if (hit.matID == 1) {
            albedo = float3(0.72f, 0.75f, 0.80f);
            roughness = 0.24f;
            metallic = 0.85f;
        } else if (hit.matID == 2) {
            albedo = float3(0.88f, 0.64f, 0.32f);
            roughness = 0.28f;
            metallic = 0.90f;
        } else {
            albedo = float3(0.18f, 0.58f, 0.72f);
            roughness = 0.18f;
            metallic = 0.35f;
        }

        float ndotl = max(dot(n, sunDir), 0.0f);
        float shadow = (ndotl > 0.001f) ? calcSoftShadow(p + n * 0.01f, sunDir, u, instances, voxelAtlas) : 0.0f;

        float ao = calcRadianceAO(p, n, u, instances, voxelAtlas);
        float skyBounce = clamp(0.5f + 0.5f * n.y, 0.0f, 1.0f);
        float groundBounce = clamp(0.5f - 0.5f * n.y, 0.0f, 1.0f) * exp(-max(p.y + 1.15f, 0.0f) * 0.8f);

        float3 h = normalize(sunDir + v);
        float ndoth = max(dot(n, h), 0.0f);
        float spec = pow(ndoth, mix(64.0f, 8.0f, roughness)) * (1.0f - roughness * 0.7f);

        float fresnel = pow(1.0f - max(dot(n, v), 0.0f), 4.0f);
        float3 reflDir = reflect(rd, n);
        float3 envRefl = mix(float3(0.10f, 0.14f, 0.20f), float3(0.45f, 0.62f, 0.85f), clamp(reflDir.y * 0.5f + 0.5f, 0.0f, 1.0f));

        float3 direct = (albedo * (1.0f - metallic * 0.6f) + mix(float3(0.04f), albedo, metallic) * spec * 2.2f)
                        * float3(1.35f, 1.25f, 1.10f) * ndotl * shadow;

        float3 indirect = albedo * (
            float3(0.24f, 0.34f, 0.52f) * skyBounce * ao +
            float3(0.22f, 0.18f, 0.14f) * groundBounce * ao
        ) + envRefl * fresnel * (0.35f + 0.45f * metallic) * ao;

        col = direct + indirect;
        float fog = 1.0f - exp(-t * 0.045f);
        col = mix(col, skyCol, fog);
    }

    col = (col * (2.51f * col + 0.03f)) / (col * (2.43f * col + 0.59f) + 0.14f);
    col = pow(clamp(col, 0.0f, 1.0f), float3(1.0f / 2.2f));

    outTex.write(half4(half3(col), 1.0h), gid);
}

// ============================================================================
// 6. FAST CONTENTION-FREE GPU TRAINING (Threadgroup Gradient Reduction)
// ============================================================================

kernel void generateTrainingDataset(
    device float4* inputs [[buffer(0)]],
    device float* targets [[buffer(1)]],
    constant uint& sampleCount [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= sampleCount) return;

    float idx = float(gid) + 0.5f;
    float x = fract(idx * 0.754877666f) * 2.0f - 1.0f;
    float y = fract(idx * 0.569840291f) * 2.0f - 1.0f;
    float z = fract(idx * 0.430159709f) * 2.0f - 1.0f;

    // Exact 3 discrete archetypes used in the 3D scene (-1.0, 0.0, +1.0)
    uint mode = gid % 3;
    float latent = float(mode) - 1.0f;

    // Concentrate 50% of points near surface shell for razor-sharp bevels
    if ((gid % 2) == 0) {
        x *= 0.65f;
        y *= 0.65f;
        z *= 0.65f;
    }

    float sdf = evaluateTargetMasterSDF(float3(x, y, z), latent);
    inputs[gid] = float4(x, y, z, latent);
    targets[gid] = sdf;
}

// Dispatched with 1 threadgroup of 256 threads per mini-batch:
// Zero global atomic contention! Accumulates gradients in fast threadgroup SRAM.
#define TRAINING_ACCUMULATOR_SCALE 1048576.0f

inline void addTrainingAccumulator(threadgroup atomic_int* accumulator, float value) {
    atomic_fetch_add_explicit(
        accumulator,
        int(round(value * TRAINING_ACCUMULATOR_SCALE)),
        memory_order_relaxed
    );
}

inline float readTrainingAccumulator(threadgroup atomic_int* accumulator) {
    return float(atomic_load_explicit(accumulator, memory_order_relaxed))
        / TRAINING_ACCUMULATOR_SCALE;
}

kernel void trainMiniBatchFast(
    device const float4* inputs [[buffer(0)]],
    device const float* targets [[buffer(1)]],
    device const float* weightsFlat [[buffer(2)]],
    device float* outGradFlat [[buffer(3)]],
    device float* outLoss [[buffer(4)]],
    constant TrainParams& params [[buffer(5)]],
    constant uint& datasetSize [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]]
) {
    // Load weights into fast threadgroup memory once
    threadgroup float tgW[WEIGHT_COUNT];
    threadgroup atomic_int tgGrad[WEIGHT_COUNT];
    threadgroup atomic_int tgLoss;

    for (uint i = tid; i < WEIGHT_COUNT; i += tgSize) {
        tgW[i] = weightsFlat[i];
        atomic_store_explicit(&tgGrad[i], 0, memory_order_relaxed);
    }
    if (tid == 0) {
        atomic_store_explicit(&tgLoss, 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int H = params.hiddenSize;
    uint batch = uint(params.batchSize);
    float invBatch = 1.0f / float(batch);

    // Each of the 256 threads processes (batchSize / 256) samples sequentially in registers
    for (uint s = tid; s < batch; s += tgSize) {
        uint sampleIdx = (uint(params.stepIndex) * 997u + s * 13u) % datasetSize;
        float4 x = inputs[sampleIdx];
        float target = targets[sampleIdx];

        float z1[MAX_HIDDEN];
        float a1[MAX_HIDDEN];
        float z2[MAX_HIDDEN];
        float a2[MAX_HIDDEN];

        // Forward Layer 1
        for (int i = 0; i < H; ++i) {
            int b = i * 4;
            float sum = x.x * tgW[b] + x.y * tgW[b+1] + x.z * tgW[b+2] + x.w * tgW[b+3] + tgW[128 + i];
            z1[i] = sum;
            a1[i] = (params.activationType == 0) ? sharp_smooth_f(sum) : relu_f(sum);
        }

        // Forward Layer 2 & Output
        float pred = tgW[1248];
        for (int i = 0; i < H; ++i) {
            float sum = tgW[1184 + i];
            int row = 160 + i * MAX_HIDDEN;
            for (int j = 0; j < H; ++j) {
                sum += a1[j] * tgW[row + j];
            }
            z2[i] = sum;
            a2[i] = (params.activationType == 0) ? sharp_smooth_f(sum) : relu_f(sum);
            pred += a2[i] * tgW[1216 + i];
        }

        // Charbonnier (Smooth L1) + MSE loss for crisp zero-crossing
        float diff = pred - target;
        float charb = sqrt(diff * diff + 1e-5f);
        float loss = 0.5f * diff * diff + 0.12f * charb;
        addTrainingAccumulator(&tgLoss, loss * invBatch);

        float dPred = (diff + 0.12f * (diff / charb)) * invBatch;
        addTrainingAccumulator(&tgGrad[1248], dPred);

        float dA1[MAX_HIDDEN];
        for (int j = 0; j < H; ++j) dA1[j] = 0.0f;

        for (int i = 0; i < H; ++i) {
            addTrainingAccumulator(&tgGrad[1216 + i], dPred * a2[i]);
            float g2 = (params.activationType == 0) ? sharp_smooth_grad_f(z2[i]) : relu_grad_f(z2[i]);
            float dZ2 = dPred * tgW[1216 + i] * g2;

            addTrainingAccumulator(&tgGrad[1184 + i], dZ2);
            int row = 160 + i * MAX_HIDDEN;
            for (int j = 0; j < H; ++j) {
                addTrainingAccumulator(&tgGrad[row + j], dZ2 * a1[j]);
                dA1[j] += dZ2 * tgW[row + j];
            }
        }

        for (int j = 0; j < H; ++j) {
            float g1 = (params.activationType == 0) ? sharp_smooth_grad_f(z1[j]) : relu_grad_f(z1[j]);
            float dZ1 = dA1[j] * g1;
            addTrainingAccumulator(&tgGrad[128 + j], dZ1);
            int b = j * 4;
            addTrainingAccumulator(&tgGrad[b + 0], dZ1 * x.x);
            addTrainingAccumulator(&tgGrad[b + 1], dZ1 * x.y);
            addTrainingAccumulator(&tgGrad[b + 2], dZ1 * x.z);
            addTrainingAccumulator(&tgGrad[b + 3], dZ1 * x.w);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < WEIGHT_COUNT; i += tgSize) {
        outGradFlat[i] = readTrainingAccumulator(&tgGrad[i]);
    }
    if (tid == 0) {
        outLoss[0] = readTrainingAccumulator(&tgLoss);
    }
}

kernel void adamStepAndQuantizeFP16(
    device float* weightsFlat [[buffer(0)]],
    device float* gradFlat [[buffer(1)]],
    device float* mFlat [[buffer(2)]],
    device float* vFlat [[buffer(3)]],
    device half* fp16WeightsFlat [[buffer(4)]],
    constant TrainParams& params [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= WEIGHT_COUNT) return;

    float g = clamp(gradFlat[gid], -2.0f, 2.0f);
    float m = params.beta1 * mFlat[gid] + (1.0f - params.beta1) * g;
    float v = params.beta2 * vFlat[gid] + (1.0f - params.beta2) * (g * g);

    mFlat[gid] = m;
    vFlat[gid] = v;

    float t = float(params.stepIndex + 1);
    float mHat = m / (1.0f - pow(params.beta1, t));
    float vHat = v / (1.0f - pow(params.beta2, t));

    float w = weightsFlat[gid] - params.learningRate * mHat / (sqrt(vHat) + params.eps);
    weightsFlat[gid] = w;
    fp16WeightsFlat[gid] = half(w);
}

// ============================================================================
// 7. HARDWARE BENCHMARK KERNEL (Batched FP16 Throughput)
// ============================================================================

kernel void benchmarkMLPThroughput(
    device const float4* inputs [[buffer(0)]],
    device const float* targets [[buffer(1)]],
    device const half* globalWeights [[buffer(2)]],
    device float* outErrors [[buffer(3)]],
    device atomic_uint* nanInfCounter [[buffer(4)]],
    constant int& hiddenSize [[buffer(5)]],
    constant int& actType [[buffer(6)]],
    constant uint& count [[buffer(7)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]]
) {
    threadgroup half tgWeights[WEIGHT_COUNT];
    for (uint i = tid; i < WEIGHT_COUNT; i += tgSize) {
        tgWeights[i] = globalWeights[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gid >= count) return;

    float4 inp = inputs[gid % 32768];
    half pred = evaluateNeuralMLP_Cached(
        half3(inp.xyz), half(inp.w),
        tgWeights,
        hiddenSize, actType
    );

    float fPred = float(pred);
    if (isnan(fPred) || isinf(fPred)) {
        atomic_fetch_add_explicit(nanInfCounter, 1u, memory_order_relaxed);
        outErrors[gid] = 1.0f;
    } else {
        outErrors[gid] = abs(fPred - targets[gid % 32768]);
    }
}
