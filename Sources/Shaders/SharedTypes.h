#ifndef SharedTypes_h
#define SharedTypes_h

#ifndef __METAL_VERSION__
#include <stdint.h>
#endif
#include <simd/simd.h>

#define MAX_HIDDEN 32
#define IN_DIM 4      // x, y, z, latent_code
#define OUT_DIM 1     // SDF distance

struct NetworkWeightsFP32 {
    float w1[MAX_HIDDEN * IN_DIM];
    float b1[MAX_HIDDEN];
    float w2[MAX_HIDDEN * MAX_HIDDEN];
    float b2[MAX_HIDDEN];
    float w3[MAX_HIDDEN];
    float b3;
};

struct RenderUniforms {
    simd_float2 resolution;
    float time;
    float sunAngle;
    simd_float3 cameraPos;
    float cameraYaw;
    float cameraPitch;
    float cameraDist;
    int renderMode;      // 0 = Analytical Reference, 1 = Neural (sharp_smooth), 2 = Neural (ReLU)
    int hiddenSize;      // 16, 24, or 32
    int instanceCount;   // number of instances in scene
    int gridResolution;  // 3D grid resolution for GI/AO acceleration
};

struct InstanceData {
    simd_float3 position;
    float scale;
    float rotY;
    float latentCode;    // -1.0 = Mechanical Gear/Arch, 0.0 = Chamfered Core, +1.0 = Ribbed Monolith
    int materialID;
    float pad;
};

struct TrainParams {
    int hiddenSize;
    int activationType;  // 0 = sharp_smooth, 1 = ReLU
    int batchSize;
    int stepIndex;
    float learningRate;
    float beta1;
    float beta2;
    float eps;
};

struct LossSample {
    float lossValue;
    float fp16QuantError;
    uint32_t nanCount;
    uint32_t infCount;
};

#endif /* SharedTypes_h */
