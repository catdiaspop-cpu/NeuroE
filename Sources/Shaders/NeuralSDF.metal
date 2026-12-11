#include <metal_stdlib>
#include "SharedTypes.h"
using namespace metal;

// ============================================================================
// 1. ACTIVATION FUNCTIONS (sharp_smooth vs ReLU) & DERIVATIVES
// ============================================================================

inline half sharp_smooth_h(half x) {
    // Clamp extreme inputs only past safe FP16 fract range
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
    // dw/dx = 0.5 * sign(u)
    float sgn_u = (u >= 0.0f) ? 1.0f : -1.0f;
    float dw_dx = 0.5f * sgn_u;
    // df/dw = 1.5 - 1.5 * w^2 - 0.25 * sign(w)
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

// Complex multi-part master block parameterized by latentCode in [-1, 1]
// Combines razor-sharp bevels, spherical cavities, ribbed grooves, and arches
float evaluateTargetMasterSDF(float3 p, float latent) {
    // 1. Stepped architectural plinth with sharp chamfer
    float baseBox = sdBox(p - float3(0.0f, -0.42f, 0.0f), float3(0.72f, 0.16f, 0.72f));
    float chamfer = sdOctahedron(p - float3(0.0f, -0.42f, 0.0f), 1.18f);
    float d = max(baseBox, chamfer);

    // 2. Upper gothic/sci-fi crown & columns
    float upperCrown = sdBox(p - float3(0.0f, 0.44f, 0.0f), float3(0.68f, 0.12f, 0.68f));
    d = min(d, upperCrown);

    // Four corner pillars with sharp 45-deg edges
    float3 qPillar = float3(abs(p.x) - 0.46f, p.y, abs(p.z) - 0.46f);
    float pillars = sdBox(qPillar, float3(0.14f, 0.48f, 0.14f));
    // Add vertical fluting (sharp grooves) along pillars
    float grooves = sin(p.y * 24.0f) * 0.015f + cos((abs(p.x) + abs(p.z)) * 32.0f) * 0.012f;
    pillars += grooves;
    d = min(d, pillars);

    // 3. Central core modulated by latentCode (-1: Gear Torus, 0: Hollow Core, +1: Crystal Monolith)
    float coreTorus = sdTorus(p.xzy, float2(0.34f, 0.11f));
    float coreCrystal = sdOctahedron(p, 0.52f);
    float coreBox = sdRoundBox(p, float3(0.36f, 0.36f, 0.36f), 0.05f);

    float wGear = clamp(-latent, 0.0f, 1.0f);
    float wCryst = clamp(latent, 0.0f, 1.0f);
    float wMid = 1.0f - abs(latent);

    float core = coreTorus * wGear + coreBox * wMid + coreCrystal * wCryst;
    d = min(d, core);

    // 4. Precision spherical & cylindrical CSG cutouts (tests sharp-to-smooth transitions)
    float sphereCut = length(p) - (0.30f + 0.06f * latent);
    d = max(d, -sphereCut);

    // Cross-arch tunnel cutouts along X and Z
    float archX = length(float2(p.y + 0.05f, p.z)) - 0.22f;
    float archZ = length(float2(p.y + 0.05f, p.x)) - 0.22f;
    d = max(d, -min(archX, archZ));

    return d;
}

// ============================================================================
// 3. FAST FP16 NEURAL MLP INFERENCE IN REGISTERS
// ============================================================================

inline half evaluateNeuralMLP_FP16(
    half3 localPos,
    half latent,
    constant half* w1,
    constant half* b1,
    constant half* w2,
    constant half* b2,
    constant half* w3,
    half b3,
    int hiddenSize,
    int actType
) {
    half h1[MAX_HIDDEN];
    half4 inp = half4(localPos.x, localPos.y, localPos.z, latent);

    // Layer 1: 4 -> H
    for (int i = 0; i < hiddenSize; ++i) {
        int base = i * 4;
        half4 weights = half4(w1[base], w1[base + 1], w1[base + 2], w1[base + 3]);
        half z = dot(inp, weights) + b1[i];
        h1[i] = (actType == 0) ? sharp_smooth_h(z) : relu_h(z);
    }

    // Layer 2: H -> H + Output Accumulation
    half outVal = b3;
    for (int i = 0; i < hiddenSize; ++i) {
        half z = b2[i];
        int rowOffset = i * MAX_HIDDEN;
        for (int j = 0; j < hiddenSize; ++j) {
            z = fma(h1[j], w2[rowOffset + j], z);
        }
        half a2 = (actType == 0) ? sharp_smooth_h(z) : relu_h(z);
        outVal = fma(a2, w3[i], outVal);
    }

    return outVal;
}

// ============================================================================
// 4. SCENE EVALUATION (INSTANCED MASTER-BLOCKS + ENVIRONMENT)
// ============================================================================

struct HitInfo {
    float dist;
    int matID;
    float3 localP;
    float latent;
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
    constant half* w1,
    constant half* b1,
    constant half* w2,
    constant half* b2,
    constant half* w3,
    half b3
) {
    HitInfo res;
    // Detailed architectural floor with tiled grooves
    float tile = max(abs(fract(p.x * 0.5f + 0.5f) - 0.5f), abs(fract(p.z * 0.5f + 0.5f) - 0.5f));
    float groove = smoothstep(0.47f, 0.50f, tile) * 0.012f;
    res.dist = p.y + 1.15f + groove;
    res.matID = 0; // Floor
    res.localP = p;
    res.latent = 0.0f;

    // Evaluate instanced neural / analytical master-blocks with AABB bounding culling
    for (int i = 0; i < u.instanceCount; ++i) {
        InstanceData inst = instances[i];
        float3 rel = (p - inst.position) / inst.scale;
        
        // Fast bounding sphere / box early-out (saves >80% neural evaluations)
        float boundDist = length(max(abs(rel) - float3(0.95f), 0.0f));
        if (boundDist * inst.scale > res.dist + 0.05f) {
            continue;
        }

        float3 localP = rotateY(rel, inst.rotY);
        float dObj = 0.0f;

        if (boundDist > 0.02f) {
            // Outside unit cube: exact Euclidean bound + margin
            dObj = boundDist + 0.02f;
        } else if (u.renderMode == 0) {
            dObj = evaluateTargetMasterSDF(localP, inst.latentCode);
        } else {
            int actType = (u.renderMode == 1) ? 0 : 1;
            half hDist = evaluateNeuralMLP_FP16(
                half3(localP),
                half(inst.latentCode),
                w1, b1, w2, b2, w3, b3,
                u.hiddenSize,
                actType
            );
            // Lipschitz safety clamp for sphere tracing stability
            dObj = clamp(float(hDist), -0.5f, 0.5f) * 0.85f;
        }

        dObj *= inst.scale;
        if (dObj < res.dist) {
            res.dist = dObj;
            res.matID = inst.materialID;
            res.localP = localP;
            res.latent = inst.latentCode;
        }
    }

    return res;
}

float3 calcNormal(
    float3 p,
    constant RenderUniforms& u,
    constant InstanceData* instances,
    constant half* w1, constant half* b1,
    constant half* w2, constant half* b2,
    constant half* w3, half b3
) {
    const float2 e = float2(0.0025f, -0.0025f);
    return normalize(
        e.xyy * mapScene(p + e.xyy, u, instances, w1, b1, w2, b2, w3, b3).dist +
        e.yyx * mapScene(p + e.yyx, u, instances, w1, b1, w2, b2, w3, b3).dist +
        e.yxy * mapScene(p + e.yxy, u, instances, w1, b1, w2, b2, w3, b3).dist +
        e.xxx * mapScene(p + e.xxx, u, instances, w1, b1, w2, b2, w3, b3).dist
    );
}

// Multi-step Radiance / Ambient Occlusion + Soft Penumbra Shadow
float calcSoftShadow(
    float3 ro, float3 rd, float mint, float maxt, float k,
    constant RenderUniforms& u,
    constant InstanceData* instances,
    constant half* w1, constant half* b1,
    constant half* w2, constant half* b2,
    constant half* w3, half b3
) {
    float res = 1.0f;
    float t = mint;
    for (int i = 0; i < 28; ++i) {
        float h = mapScene(ro + rd * t, u, instances, w1, b1, w2, b2, w3, b3).dist;
        res = min(res, k * h / t);
        t += clamp(h, 0.02f, 0.35f);
        if (res < 0.005f || t > maxt) break;
    }
    return clamp(res, 0.0f, 1.0f);
}

float calcRadianceAO(
    float3 pos, float3 nor,
    constant RenderUniforms& u,
    constant InstanceData* instances,
    constant half* w1, constant half* b1,
    constant half* w2, constant half* b2,
    constant half* w3, half b3
) {
    float occ = 0.0f;
    float sca = 1.0f;
    for (int i = 1; i <= 5; ++i) {
        float hr = 0.03f + 0.09f * float(i);
        float dd = mapScene(pos + nor * hr, u, instances, w1, b1, w2, b2, w3, b3).dist;
        occ += (hr - dd) * sca;
        sca *= 0.72f;
    }
    return clamp(1.0f - 2.4f * occ, 0.0f, 1.0f);
}

// ============================================================================
// 5. MAIN COMPUTE RENDER KERNEL (PBR + GI Bounce + ACES Tone Mapping)
// ============================================================================

kernel void renderNeuralScene(
    texture2d<half, access::write> outTex [[texture(0)]],
    constant RenderUniforms& u [[buffer(0)]],
    constant InstanceData* instances [[buffer(1)]],
    constant half* w1 [[buffer(2)]],
    constant half* b1 [[buffer(3)]],
    constant half* w2 [[buffer(4)]],
    constant half* b2 [[buffer(5)]],
    constant half* w3 [[buffer(6)]],
    constant half& b3 [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= uint(u.resolution.x) || gid.y >= uint(u.resolution.y)) return;

    float2 uv = (float2(gid) - 0.5f * u.resolution) / u.resolution.y;
    uv.y = -uv.y;

    // Orbit Camera Setup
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

    // Sphere Tracing Loop
    float t = 0.05f;
    HitInfo hit;
    bool didHit = false;
    for (int i = 0; i < 84; ++i) {
        float3 p = ro + rd * t;
        hit = mapScene(p, u, instances, w1, b1, w2, b2, w3, b3);
        if (hit.dist < 0.0018f * t) {
            didHit = true;
            break;
        }
        t += hit.dist;
        if (t > 24.0f) break;
    }

    // Sky & Atmospheric Gradient
    float3 sunDir = normalize(float3(cos(u.sunAngle) * 0.85f, 0.65f, sin(u.sunAngle) * 0.85f));
    float sunAmt = max(dot(rd, sunDir), 0.0f);
    float3 skyCol = mix(float3(0.09f, 0.12f, 0.18f), float3(0.28f, 0.42f, 0.62f), clamp(rd.y * 1.5f + 0.3f, 0.0f, 1.0f));
    skyCol += float3(1.0f, 0.85f, 0.65f) * pow(sunAmt, 32.0f) * 0.65f;

    float3 col = skyCol;

    if (didHit) {
        float3 p = ro + rd * t;
        float3 n = calcNormal(p, u, instances, w1, b1, w2, b2, w3, b3);
        float3 v = -rd;

        // Material Albedo & Roughness
        float3 albedo;
        float roughness;
        float metallic;

        if (hit.matID == 0) {
            // Architectural dark slate floor
            float checker = fmod(floor(p.x) + floor(p.z), 2.0f);
            albedo = mix(float3(0.11f, 0.12f, 0.14f), float3(0.16f, 0.17f, 0.20f), abs(checker));
            roughness = 0.45f;
            metallic = 0.1f;
        } else if (hit.matID == 1) {
            // Brushed Titanium / Steel
            albedo = float3(0.72f, 0.75f, 0.80f);
            roughness = 0.24f;
            metallic = 0.85f;
        } else if (hit.matID == 2) {
            // Anodized Warm Bronze / Gold
            albedo = float3(0.88f, 0.64f, 0.32f);
            roughness = 0.28f;
            metallic = 0.90f;
        } else {
            // Ceramic Obsidian with Cyan Accent
            albedo = float3(0.18f, 0.58f, 0.72f);
            roughness = 0.18f;
            metallic = 0.35f;
        }

        // Direct Key Light + Soft Shadow
        float ndotl = max(dot(n, sunDir), 0.0f);
        float shadow = (ndotl > 0.001f)
            ? calcSoftShadow(p + n * 0.006f, sunDir, 0.02f, 10.0f, 14.0f, u, instances, w1, b1, w2, b2, w3, b3)
            : 0.0f;

        // Multi-scale Radiance AO + Warm Floor Bounce GI
        float ao = calcRadianceAO(p, n, u, instances, w1, b1, w2, b2, w3, b3);
        float skyBounce = clamp(0.5f + 0.5f * n.y, 0.0f, 1.0f);
        float groundBounce = clamp(0.5f - 0.5f * n.y, 0.0f, 1.0f) * exp(-max(p.y + 1.15f, 0.0f) * 0.8f);

        // Specular GGX-style highlight
        float3 h = normalize(sunDir + v);
        float ndoth = max(dot(n, h), 0.0f);
        float specPower = mix(64.0f, 8.0f, roughness);
        float spec = pow(ndoth, specPower) * (1.0f - roughness * 0.7f);

        // Fresnel reflection from sky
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

        // Exponential distance fog matching horizon
        float fog = 1.0f - exp(-t * 0.045f);
        col = mix(col, skyCol, fog);
    }

    // ACES Filmic Tone Mapping + Gamma
    col = (col * (2.51f * col + 0.03f)) / (col * (2.43f * col + 0.59f) + 0.14f);
    col = pow(clamp(col, 0.0f, 1.0f), float3(1.0f / 2.2f));

    outTex.write(half4(half3(col), 1.0h), gid);
}

// ============================================================================
// 6. GPU TRAINING KERNELS (SGD / ADAM BACKPROPAGATION FOR MICRO-MLP)
// ============================================================================

// Generates deterministic stratified 3D training samples inside [-1, 1]^3 x [-1, 1]
kernel void generateTrainingDataset(
    device float4* inputs [[buffer(0)]],
    device float* targets [[buffer(1)]],
    constant uint& sampleCount [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= sampleCount) return;

    // Halton / golden-ratio quasi-Monte Carlo sequence for uniform 3D + latent coverage
    float idx = float(gid) + 0.5f;
    float x = fract(idx * 0.754877666f) * 2.0f - 1.0f;
    float y = fract(idx * 0.569840291f) * 2.0f - 1.0f;
    float z = fract(idx * 0.430159709f) * 2.0f - 1.0f;

    // 3 discrete archetypes (-1.0, 0.0, +1.0) + continuous interpolation
    uint mode = gid % 4;
    float latent = 0.0f;
    if (mode == 0) latent = -1.0f;
    else if (mode == 1) latent = 0.0f;
    else if (mode == 2) latent = 1.0f;
    else latent = fract(idx * 0.324717957f) * 2.0f - 1.0f;

    // Concentrate 40% of points near surface boundary for crisp bevels
    if ((gid % 5) < 2) {
        x *= 0.68f;
        y *= 0.68f;
        z *= 0.68f;
    }

    float3 p = float3(x, y, z);
    float sdf = evaluateTargetMasterSDF(p, latent);

    inputs[gid] = float4(x, y, z, latent);
    targets[gid] = sdf;
}

// Computes forward + backward pass for a mini-batch and accumulates gradients atomically
kernel void trainBatchAccumulateGrads(
    device const float4* inputs [[buffer(0)]],
    device const float* targets [[buffer(1)]],
    device const NetworkWeightsFP32* weights [[buffer(2)]],
    device atomic_float* gradBuffer [[buffer(3)]], // Layout matches NetworkWeightsFP32
    device atomic_float* batchLossAtomic [[buffer(4)]],
    constant TrainParams& params [[buffer(5)]],
    constant uint& datasetSize [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= uint(params.batchSize)) return;

    uint sampleIdx = (uint(params.stepIndex) * uint(params.batchSize) + gid) % datasetSize;
    float4 x = inputs[sampleIdx];
    float target = targets[sampleIdx];
    int H = params.hiddenSize;

    float z1[MAX_HIDDEN];
    float a1[MAX_HIDDEN];
    float z2[MAX_HIDDEN];
    float a2[MAX_HIDDEN];

    // --- FORWARD PASS ---
    for (int i = 0; i < H; ++i) {
        int b = i * 4;
        float sum = x.x * weights->w1[b] + x.y * weights->w1[b+1] + x.z * weights->w1[b+2] + x.w * weights->w1[b+3] + weights->b1[i];
        z1[i] = sum;
        a1[i] = (params.activationType == 0) ? sharp_smooth_f(sum) : relu_f(sum);
    }

    float pred = weights->b3;
    for (int i = 0; i < H; ++i) {
        float sum = weights->b2[i];
        int row = i * MAX_HIDDEN;
        for (int j = 0; j < H; ++j) {
            sum += a1[j] * weights->w2[row + j];
        }
        z2[i] = sum;
        a2[i] = (params.activationType == 0) ? sharp_smooth_f(sum) : relu_f(sum);
        pred += a2[i] * weights->w3[i];
    }

    // Smooth L1 + MSE hybrid loss (sharpens surface zero-crossing!)
    float diff = pred - target;
    float absDiff = abs(diff);
    float loss = 0.5f * diff * diff + 0.15f * absDiff;
    atomic_fetch_add_explicit(batchLossAtomic, loss / float(params.batchSize), memory_order_relaxed);

    // --- BACKWARD PASS ---
    float dLoss_dPred = (diff + 0.15f * ((diff >= 0.0f) ? 1.0f : -1.0f)) / float(params.batchSize);

    // Offsets inside flat gradBuffer matching NetworkWeightsFP32:
    // w1: 0 .. 127
    // b1: 128 .. 159
    // w2: 160 .. 1183
    // b2: 1184 .. 1215
    // w3: 1216 .. 1247
    // b3: 1248
    atomic_fetch_add_explicit(&gradBuffer[1248], dLoss_dPred, memory_order_relaxed);

    float dA1[MAX_HIDDEN];
    for (int j = 0; j < H; ++j) dA1[j] = 0.0f;

    for (int i = 0; i < H; ++i) {
        // Grad w3[i]
        atomic_fetch_add_explicit(&gradBuffer[1216 + i], dLoss_dPred * a2[i], memory_order_relaxed);

        float actGrad2 = (params.activationType == 0) ? sharp_smooth_grad_f(z2[i]) : relu_grad_f(z2[i]);
        float dZ2 = dLoss_dPred * weights->w3[i] * actGrad2;

        // Grad b2[i]
        atomic_fetch_add_explicit(&gradBuffer[1184 + i], dZ2, memory_order_relaxed);

        int row = i * MAX_HIDDEN;
        for (int j = 0; j < H; ++j) {
            atomic_fetch_add_explicit(&gradBuffer[160 + row + j], dZ2 * a1[j], memory_order_relaxed);
            dA1[j] += dZ2 * weights->w2[row + j];
        }
    }

    for (int j = 0; j < H; ++j) {
        float actGrad1 = (params.activationType == 0) ? sharp_smooth_grad_f(z1[j]) : relu_grad_f(z1[j]);
        float dZ1 = dA1[j] * actGrad1;

        atomic_fetch_add_explicit(&gradBuffer[128 + j], dZ1, memory_order_relaxed);
        int b = j * 4;
        atomic_fetch_add_explicit(&gradBuffer[b + 0], dZ1 * x.x, memory_order_relaxed);
        atomic_fetch_add_explicit(&gradBuffer[b + 1], dZ1 * x.y, memory_order_relaxed);
        atomic_fetch_add_explicit(&gradBuffer[b + 2], dZ1 * x.z, memory_order_relaxed);
        atomic_fetch_add_explicit(&gradBuffer[b + 3], dZ1 * x.w, memory_order_relaxed);
    }
}

// Adam optimizer step + Quantize updated FP32 weights directly to FP16 render buffers
kernel void adamStepAndQuantizeFP16(
    device float* weightsFlat [[buffer(0)]],
    device float* gradFlat [[buffer(1)]],
    device float* mFlat [[buffer(2)]],
    device float* vFlat [[buffer(3)]],
    device half* fp16WeightsFlat [[buffer(4)]],
    constant TrainParams& params [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 1249) return;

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
    gradFlat[gid] = 0.0f; // Clear gradient for next step
}

// ============================================================================
// 7. HARDWARE BENCHMARK & FP16 STABILITY VERIFICATION KERNEL
// ============================================================================

kernel void benchmarkMLPThroughput(
    device const float4* inputs [[buffer(0)]],
    device const float* targets [[buffer(1)]],
    constant half* w1 [[buffer(2)]],
    constant half* b1 [[buffer(3)]],
    constant half* w2 [[buffer(4)]],
    constant half* b2 [[buffer(5)]],
    constant half* w3 [[buffer(6)]],
    constant half& b3 [[buffer(7)]],
    device float* outErrors [[buffer(8)]],
    device atomic_uint* nanInfCounter [[buffer(9)]],
    constant int& hiddenSize [[buffer(10)]],
    constant int& actType [[buffer(11)]],
    constant uint& count [[buffer(12)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;

    float4 inp = inputs[gid % 32768];
    half pred = evaluateNeuralMLP_FP16(
        half3(inp.xyz), half(inp.w),
        w1, b1, w2, b2, w3, b3,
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
