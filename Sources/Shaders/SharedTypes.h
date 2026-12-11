#ifndef SharedTypes_h
#define SharedTypes_h

#ifndef __METAL_VERSION__
#include <stdint.h>
#endif
#include <simd/simd.h>

#define MAX_HIDDEN 32
#define IN_DIM 4
#define OUT_DIM 1
#define WEIGHT_COUNT 1249
#define VOXEL_RES 48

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
    int instanceCount;
    int voxelRes;
};

struct InstanceData {
    simd_float3 position;
    float scale;
    float rotY;
    float latentCode;    // -1.0 = Slice 0, 0.0 = Slice 1, +1.0 = Slice 2
    int materialID;
    int archetypeIndex;  // 0, 1, or 2 in 3D texture array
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

struct BakeParams {
    int hiddenSize;
    int activationType;
    int voxelRes;
    int archetypeIndex;
    float latentCode;
};

#endif /* SharedTypes_h */
