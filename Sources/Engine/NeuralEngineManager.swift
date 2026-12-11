import Foundation
import Metal
import MetalKit
import simd
import Combine

enum RenderModeOption: Int, CaseIterable, Identifiable {
    case analytical = 0
    case neuralSharpSmooth = 1
    case neuralReLU = 2

    var id: Int { rawValue }
    var title: String {
        switch self {
        case .analytical: return "Эталон SDF"
        case .neuralSharpSmooth: return "sharp_smooth (60 FPS)"
        case .neuralReLU: return "ReLU (60 FPS)"
        }
    }
}

enum ActivationOption: Int, CaseIterable, Identifiable {
    case sharpSmooth = 0
    case relu = 1

    var id: Int { rawValue }
    var title: String {
        switch self {
        case .sharpSmooth: return "sharp_smooth"
        case .relu: return "ReLU"
        }
    }
}

struct LossPoint: Identifiable {
    let id = UUID()
    let step: Int
    let loss: Float
}

final class NeuralEngineManager: ObservableObject {
    let device: MTLDevice
    let commandQueue: MTLCommandQueue

    private var renderPipeline: MTLComputePipelineState!
    private var bakePipeline: MTLComputePipelineState!
    private var genDatasetPipeline: MTLComputePipelineState!
    private var trainBatchPipeline: MTLComputePipelineState!
    private var adamStepPipeline: MTLComputePipelineState!
    private var benchmarkPipeline: MTLComputePipelineState!

    // Scene & Camera
    @Published var renderMode: RenderModeOption = .analytical
    @Published var resolutionScale: Float = 1.0
    @Published var sunAngle: Float = 0.75
    @Published var autoRotate: Bool = true
    @Published var hiddenSize: Int = 24 {
        didSet {
            if !isTraining {
                rebakeAllVoxelCaches()
            }
        }
    }

    // Live Render Metrics
    @Published var currentFPS: Double = 60.0
    @Published var lastGPUMs: Double = 0.0
    @Published var avgGPUMs: Double = 0.0
    @Published var lastBakeMs: Double = 0.0

    // Training State
    @Published var selectedTrainActivation: ActivationOption = .sharpSmooth
    @Published var targetSteps: Int = 3000
    @Published var learningRate: Float = 0.012
    @Published var isTraining: Bool = false
    @Published var currentStep: Int = 0
    @Published var currentLoss: Float = 1.0
    @Published var stepsPerSecond: Double = 0.0
    @Published var sharpSmoothLossHistory: [LossPoint] = []
    @Published var reluLossHistory: [LossPoint] = []
    @Published var lastSharpSmoothFinalLoss: Float? = nil
    @Published var lastReLUFinalLoss: Float? = nil

    // Diagnostics
    @Published var consoleLog: String = ""
    @Published var isBenchmarking: Bool = false

    // Camera Orbit
    var cameraYaw: Float = 0.65
    var cameraPitch: Float = 0.38
    var cameraDist: Float = 5.4

    // Buffers & 3D Voxel Atlases (3 archetypes * 48 slices = 144 slices of 48x48 r16Float)
    private let voxelRes = 48
    private var sharpVoxelAtlas: MTLTexture!
    private var reluVoxelAtlas: MTLTexture!

    private var instanceBuffer: MTLBuffer!
    private var instanceCount: Int = 0

    private var sharpWeightsFP32: MTLBuffer!
    private var sharpWeightsFP16: MTLBuffer!
    private var reluWeightsFP32: MTLBuffer!
    private var reluWeightsFP16: MTLBuffer!

    private var gradBuffer: MTLBuffer!
    private var mBuffer: MTLBuffer!
    private var vBuffer: MTLBuffer!
    private var batchLossBuffer: MTLBuffer!

    private let datasetSize: Int = 32768
    private var datasetInputs: MTLBuffer!
    private var datasetTargets: MTLBuffer!

    private var frameTimeHistory: [Double] = []
    private var startTime: CFTimeInterval = CACurrentMediaTime()

    init() {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let queue = dev.makeCommandQueue() else {
            fatalError("Metal is not supported on this device")
        }
        self.device = dev
        self.commandQueue = queue

        setupPipelines()
        setupBuffersAndTextures()
        buildComplexScene()
        generateDatasetOnGPU()
        rebakeAllVoxelCaches()

        appendLog("Инициализация v2 (Batch MLP + 3D Voxel Cache) завершена.")
        appendLog("GPU: \(device.name) | Threadgroup SRAM: \(device.maxThreadgroupMemoryLength / 1024) KB")
        appendLog("Время запекания 331,776 точек MLP -> 3D Atlas: \(String(format: "%.2f", lastBakeMs)) ms")
    }

    private func setupPipelines() {
        guard let library = device.makeDefaultLibrary() else {
            fatalError("Failed to load default Metal library")
        }

        func makeCompute(_ name: String) -> MTLComputePipelineState {
            guard let fn = library.makeFunction(name: name) else {
                fatalError("Missing Metal kernel: \(name)")
            }
            return try! device.makeComputePipelineState(function: fn)
        }

        renderPipeline = makeCompute("renderNeuralScene")
        bakePipeline = makeCompute("bakeNeuralToVoxelCache")
        genDatasetPipeline = makeCompute("generateTrainingDataset")
        trainBatchPipeline = makeCompute("trainMiniBatchFast")
        adamStepPipeline = makeCompute("adamStepAndQuantizeFP16")
        benchmarkPipeline = makeCompute("benchmarkMLPThroughput")
    }

    private func setupBuffersAndTextures() {
        let totalFloats = 1249
        let fp32Bytes = totalFloats * MemoryLayout<Float>.stride
        let fp16Bytes = totalFloats * MemoryLayout<UInt16>.stride

        sharpWeightsFP32 = device.makeBuffer(length: fp32Bytes, options: .storageModeShared)!
        sharpWeightsFP16 = device.makeBuffer(length: fp16Bytes, options: .storageModeShared)!
        reluWeightsFP32 = device.makeBuffer(length: fp32Bytes, options: .storageModeShared)!
        reluWeightsFP16 = device.makeBuffer(length: fp16Bytes, options: .storageModeShared)!

        gradBuffer = device.makeBuffer(length: fp32Bytes, options: .storageModeShared)!
        mBuffer = device.makeBuffer(length: fp32Bytes, options: .storageModeShared)!
        vBuffer = device.makeBuffer(length: fp32Bytes, options: .storageModeShared)!
        batchLossBuffer = device.makeBuffer(length: MemoryLayout<Float>.stride, options: .storageModeShared)!

        datasetInputs = device.makeBuffer(length: datasetSize * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared)!
        datasetTargets = device.makeBuffer(length: datasetSize * MemoryLayout<Float>.stride, options: .storageModeShared)!

        // 2D Texture Array storing 3 archetypes * 48 Z-slices = 144 slices
        let texDesc = MTLTextureDescriptor()
        texDesc.textureType = .type2DArray
        texDesc.pixelFormat = .r16Float
        texDesc.width = voxelRes
        texDesc.height = voxelRes
        texDesc.arrayLength = voxelRes * 3
        texDesc.usage = [.shaderRead, .shaderWrite]
        texDesc.storageMode = .private

        sharpVoxelAtlas = device.makeTexture(descriptor: texDesc)!
        reluVoxelAtlas = device.makeTexture(descriptor: texDesc)!

        initializeWeights(fp32Buf: sharpWeightsFP32, fp16Buf: sharpWeightsFP16, isPeriodic: true)
        initializeWeights(fp32Buf: reluWeightsFP32, fp16Buf: reluWeightsFP16, isPeriodic: false)
    }

    func initializeWeights(fp32Buf: MTLBuffer, fp16Buf: MTLBuffer, isPeriodic: Bool) {
        let ptr32 = fp32Buf.contents().bindMemory(to: Float.self, capacity: 1249)
        let ptr16 = fp16Buf.contents().bindMemory(to: UInt16.self, capacity: 1249)

        var seed: UInt64 = isPeriodic ? 771239 : 987654
        func nextRand() -> Float {
            seed = seed &* 6364136223846793005 &+ 1442695040888963407
            let u = Float((seed >> 33)) / Float(UInt32.max)
            return u * 2.0 - 1.0
        }

        // Balanced frequency initialization for smooth + sharp convergence
        let scale1: Float = isPeriodic ? 1.45 : 0.65
        for i in 0..<128 {
            ptr32[i] = nextRand() * scale1
        }
        for i in 128..<160 {
            ptr32[i] = nextRand() * 0.20
        }

        let scale2: Float = isPeriodic ? 0.35 : 0.35
        for i in 160..<1184 {
            ptr32[i] = nextRand() * scale2
        }
        for i in 1184..<1216 {
            ptr32[i] = 0.02
        }

        for i in 1216..<1248 {
            ptr32[i] = nextRand() * 0.15
        }
        ptr32[1248] = 0.12

        for i in 0..<1249 {
            ptr16[i] = Float16(ptr32[i]).bitPattern
        }
    }

    private func buildComplexScene() {
        var list: [InstanceData] = []

        // Central Hero Sanctuary Tower (Archetype 1: Chamfered Arch, Archetype 2: Crystal Monolith)
        list.append(InstanceData(position: SIMD3<Float>(0, -0.35, 0), scale: 1.05, rotY: 0.0, latentCode: 0.0, materialID: 2, archetypeIndex: 1))
        list.append(InstanceData(position: SIMD3<Float>(0, 0.88, 0), scale: 0.72, rotY: 0.785, latentCode: 1.0, materialID: 3, archetypeIndex: 2))

        // Inner Ring of 6 Mechanical Gear-Nodes (Archetype 0: Gear Torus)
        for i in 0..<6 {
            let angle = Float(i) * (.pi * 2.0 / 6.0)
            let r: Float = 1.95
            let pos = SIMD3<Float>(cos(angle) * r, -0.52, sin(angle) * r)
            list.append(InstanceData(position: pos, scale: 0.78, rotY: angle, latentCode: -1.0, materialID: 1, archetypeIndex: 0))
        }

        // Outer Colonnade of 12 Tall Architectural Pillars
        for i in 0..<6 {
            let angle = Float(i) * (.pi * 2.0 / 6.0) + 0.52
            let r: Float = 3.25
            let posBase = SIMD3<Float>(cos(angle) * r, -0.55, sin(angle) * r)
            let posTop  = SIMD3<Float>(cos(angle) * r, 0.48, sin(angle) * r)
            list.append(InstanceData(position: posBase, scale: 0.72, rotY: -angle, latentCode: 0.0, materialID: 1, archetypeIndex: 1))
            list.append(InstanceData(position: posTop, scale: 0.58, rotY: angle * 0.5, latentCode: 1.0, materialID: 2, archetypeIndex: 2))
        }

        instanceCount = list.count
        instanceBuffer = device.makeBuffer(
            bytes: list,
            length: list.count * MemoryLayout<InstanceData>.stride,
            options: .storageModeShared
        )!
    }

    private func generateDatasetOnGPU() {
        guard let cmd = commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else { return }

        var count = UInt32(datasetSize)
        enc.setComputePipelineState(genDatasetPipeline)
        enc.setBuffer(datasetInputs, offset: 0, index: 0)
        enc.setBuffer(datasetTargets, offset: 0, index: 1)
        enc.setBytes(&count, length: MemoryLayout<UInt32>.stride, index: 2)

        enc.dispatchThreads(MTLSize(width: datasetSize, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    func rebakeAllVoxelCaches() {
        let ms1 = bakeAtlas(for: .sharpSmooth)
        let ms2 = bakeAtlas(for: .relu)
        lastBakeMs = ms1 + ms2
    }

    @discardableResult
    func bakeAtlas(for act: ActivationOption) -> Double {
        guard let cmd = commandQueue.makeCommandBuffer() else { return 0 }
        let targetAtlas = (act == .sharpSmooth) ? sharpVoxelAtlas! : reluVoxelAtlas!
        let weightsBuf = (act == .sharpSmooth) ? sharpWeightsFP16! : reluWeightsFP16!

        let latents: [Float] = [-1.0, 0.0, 1.0]
        for (idx, lat) in latents.enumerated() {
            if let enc = cmd.makeComputeCommandEncoder() {
                var params = BakeParams(
                    hiddenSize: Int32(hiddenSize),
                    activationType: Int32(act.rawValue),
                    voxelRes: Int32(voxelRes),
                    archetypeIndex: Int32(idx),
                    latentCode: lat
                )
                enc.setComputePipelineState(bakePipeline)
                enc.setTexture(targetAtlas, index: 0)
                enc.setBuffer(weightsBuf, offset: 0, index: 0)
                enc.setBytes(&params, length: MemoryLayout<BakeParams>.stride, index: 1)

                let grid = MTLSize(width: voxelRes, height: voxelRes, depth: voxelRes)
                let tg = MTLSize(width: 4, height: 4, depth: 4) // 64 threads per group
                enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
                enc.endEncoding()
            }
        }

        cmd.commit()
        cmd.waitUntilCompleted()
        return (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0
    }

    // MARK: - Fast Contention-Free GPU Training Loop
    func startTraining() {
        guard !isTraining else { return }
        isTraining = true
        currentStep = 0

        let act = selectedTrainActivation
        let fp32Buf = (act == .sharpSmooth) ? sharpWeightsFP32! : reluWeightsFP32!
        let fp16Buf = (act == .sharpSmooth) ? sharpWeightsFP16! : reluWeightsFP16!

        initializeWeights(fp32Buf: fp32Buf, fp16Buf: fp16Buf, isPeriodic: act == .sharpSmooth)
        memset(gradBuffer.contents(), 0, 1249 * MemoryLayout<Float>.stride)
        memset(mBuffer.contents(), 0, 1249 * MemoryLayout<Float>.stride)
        memset(vBuffer.contents(), 0, 1249 * MemoryLayout<Float>.stride)
        bakeAtlas(for: act)

        if act == .sharpSmooth {
            sharpSmoothLossHistory.removeAll()
            renderMode = .neuralSharpSmooth
        } else {
            reluLossHistory.removeAll()
            renderMode = .neuralReLU
        }

        appendLog("Старт обучения [\(act.title)] | Hidden=\(hiddenSize) | Шагов=\(targetSteps)")
        let trainStart = CACurrentMediaTime()

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self = self else { return }
            let batchSize: Int32 = 1024
            let stepsPerCommit = 40
            var step: Int32 = 0

            while self.isTraining && step < Int32(self.targetSteps) {
                guard let cmd = self.commandQueue.makeCommandBuffer() else { break }
                let lossPtr = self.batchLossBuffer.contents().bindMemory(to: Float.self, capacity: 1)

                for _ in 0..<stepsPerCommit {
                    if step >= Int32(self.targetSteps) { break }

                    // Cosine LR decay for ultra-low final loss
                    let progress = Float(step) / Float(max(self.targetSteps, 1))
                    let cosineMult = 0.5 * (1.0 + cos(Float.pi * progress))
                    let currentLR = self.learningRate * (0.08 + 0.92 * cosineMult)

                    var params = TrainParams(
                        hiddenSize: Int32(self.hiddenSize),
                        activationType: Int32(act.rawValue),
                        batchSize: batchSize,
                        stepIndex: step,
                        learningRate: currentLR,
                        beta1: 0.9,
                        beta2: 0.999,
                        eps: 1e-7
                    )
                    var dsCount = UInt32(self.datasetSize)

                    if let enc = cmd.makeComputeCommandEncoder() {
                        enc.setComputePipelineState(self.trainBatchPipeline)
                        enc.setBuffer(self.datasetInputs, offset: 0, index: 0)
                        enc.setBuffer(self.datasetTargets, offset: 0, index: 1)
                        enc.setBuffer(fp32Buf, offset: 0, index: 2)
                        enc.setBuffer(self.gradBuffer, offset: 0, index: 3)
                        enc.setBuffer(self.batchLossBuffer, offset: 0, index: 4)
                        enc.setBytes(&params, length: MemoryLayout<TrainParams>.stride, index: 5)
                        enc.setBytes(&dsCount, length: MemoryLayout<UInt32>.stride, index: 6)

                        // Single 256-thread group per mini-batch: all reductions stay in SRAM
                        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                        enc.endEncoding()
                    }

                    if let enc2 = cmd.makeComputeCommandEncoder() {
                        enc2.setComputePipelineState(self.adamStepPipeline)
                        enc2.setBuffer(fp32Buf, offset: 0, index: 0)
                        enc2.setBuffer(self.gradBuffer, offset: 0, index: 1)
                        enc2.setBuffer(self.mBuffer, offset: 0, index: 2)
                        enc2.setBuffer(self.vBuffer, offset: 0, index: 3)
                        enc2.setBuffer(fp16Buf, offset: 0, index: 4)
                        enc2.setBytes(&params, length: MemoryLayout<TrainParams>.stride, index: 5)

                        enc2.dispatchThreads(MTLSize(width: 1249, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                        enc2.endEncoding()
                    }

                    step += 1
                }

                cmd.commit()
                cmd.waitUntilCompleted()

                // Live-bake updated weights into 3D Voxel Cache every 200 steps (~1.2 ms)
                if step % 200 == 0 {
                    _ = self.bakeAtlas(for: act)
                }

                let latestLoss = lossPtr[0]
                let elapsed = max(CACurrentMediaTime() - trainStart, 0.001)
                let sps = Double(step) / elapsed

                DispatchQueue.main.async {
                    self.currentStep = Int(step)
                    self.currentLoss = latestLoss
                    self.stepsPerSecond = sps
                    let pt = LossPoint(step: Int(step), loss: latestLoss)
                    if act == .sharpSmooth {
                        self.sharpSmoothLossHistory.append(pt)
                    } else {
                        self.reluLossHistory.append(pt)
                    }
                }
            }

            let bakeDuration = self.bakeAtlas(for: act)
            let finalLoss = self.batchLossBuffer.contents().bindMemory(to: Float.self, capacity: 1)[0]
            let totalTime = CACurrentMediaTime() - trainStart

            DispatchQueue.main.async {
                self.isTraining = false
                self.lastBakeMs = bakeDuration
                if act == .sharpSmooth {
                    self.lastSharpSmoothFinalLoss = finalLoss
                } else {
                    self.lastReLUFinalLoss = finalLoss
                }
                self.appendLog(String(format: "Готово [\(act.title)]: %d шагов за %.2f сек (%.0f шаг/с) | Final Loss = %.6f | Bake = %.2f ms",
                                      step, totalTime, Double(step)/totalTime, finalLoss, bakeDuration))
            }
        }
    }

    func stopTraining() {
        isTraining = false
    }

    // MARK: - 60 FPS Render Frame Encode
    func encodeRender(to texture: MTLTexture, commandBuffer: MTLCommandBuffer) {
        let now = Float(CACurrentMediaTime() - startTime)
        let activeSun = autoRotate ? (sunAngle + now * 0.22) : sunAngle

        var uniforms = RenderUniforms(
            resolution: SIMD2<Float>(Float(texture.width), Float(texture.height)),
            time: now,
            sunAngle: activeSun,
            cameraPos: .zero,
            cameraYaw: cameraYaw,
            cameraPitch: cameraPitch,
            cameraDist: cameraDist,
            renderMode: Int32(renderMode.rawValue),
            hiddenSize: Int32(hiddenSize),
            instanceCount: Int32(instanceCount),
            voxelRes: Int32(voxelRes)
        )

        let activeAtlas = (renderMode == .neuralReLU) ? reluVoxelAtlas! : sharpVoxelAtlas!

        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(renderPipeline)
        enc.setTexture(texture, index: 0)
        enc.setTexture(activeAtlas, index: 1)
        enc.setBytes(&uniforms, length: MemoryLayout<RenderUniforms>.stride, index: 0)
        enc.setBuffer(instanceBuffer, offset: 0, index: 1)

        let w = renderPipeline.threadExecutionWidth
        let h = renderPipeline.maxTotalThreadsPerThreadgroup / w
        let tg = MTLSize(width: w, height: h, depth: 1)
        let grid = MTLSize(width: texture.width, height: texture.height, depth: 1)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
        enc.endEncoding()

        commandBuffer.addCompletedHandler { [weak self] cb in
            guard let self = self else { return }
            let gpuDur = (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
            if gpuDur > 0 && gpuDur < 500.0 {
                DispatchQueue.main.async {
                    self.lastGPUMs = gpuDur
                    self.frameTimeHistory.append(gpuDur)
                    if self.frameTimeHistory.count > 60 {
                        self.frameTimeHistory.removeFirst()
                    }
                    let avg = self.frameTimeHistory.reduce(0, +) / Double(self.frameTimeHistory.count)
                    self.avgGPUMs = avg
                    self.currentFPS = min(120.0, 1000.0 / max(avg, 0.1))
                }
            }
        }
    }

    // MARK: - Full Hardware & Accuracy Benchmark Suite
    func runFullDiagnostics() {
        guard !isBenchmarking else { return }
        isBenchmarking = true
        appendLog("========================================")
        appendLog("ЗАПУСК ПОЛНОЙ ДИАГНОСТИКИ GPU И BATCH MLP")

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self = self else { return }

            let testCount: UInt32 = 262144
            let errBuf = self.device.makeBuffer(length: Int(testCount) * MemoryLayout<Float>.stride, options: .storageModeShared)!
            let nanBuf = self.device.makeBuffer(length: MemoryLayout<UInt32>.stride, options: .storageModeShared)!

            func benchActivation(act: ActivationOption, fp16Buf: MTLBuffer) -> (ms: Double, mae: Float, maxErr: Float, nanCount: UInt32) {
                nanBuf.contents().bindMemory(to: UInt32.self, capacity: 1)[0] = 0
                var hSize = Int32(self.hiddenSize)
                var aType = Int32(act.rawValue)
                var cnt = testCount

                // Warmup
                if let cmd = self.commandQueue.makeCommandBuffer(),
                   let enc = cmd.makeComputeCommandEncoder() {
                    enc.setComputePipelineState(self.benchmarkPipeline)
                    enc.setBuffer(self.datasetInputs, offset: 0, index: 0)
                    enc.setBuffer(self.datasetTargets, offset: 0, index: 1)
                    enc.setBuffer(fp16Buf, offset: 0, index: 2)
                    enc.setBuffer(errBuf, offset: 0, index: 3)
                    enc.setBuffer(nanBuf, offset: 0, index: 4)
                    enc.setBytes(&hSize, length: 4, index: 5)
                    enc.setBytes(&aType, length: 4, index: 6)
                    enc.setBytes(&cnt, length: 4, index: 7)
                    enc.dispatchThreads(MTLSize(width: Int(testCount), height: 1, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    enc.endEncoding()
                    cmd.commit()
                    cmd.waitUntilCompleted()
                }

                var totalGpuMs = 0.0
                for _ in 0..<10 {
                    if let cmd = self.commandQueue.makeCommandBuffer(),
                       let enc = cmd.makeComputeCommandEncoder() {
                        enc.setComputePipelineState(self.benchmarkPipeline)
                        enc.setBuffer(self.datasetInputs, offset: 0, index: 0)
                        enc.setBuffer(self.datasetTargets, offset: 0, index: 1)
                        enc.setBuffer(fp16Buf, offset: 0, index: 2)
                        enc.setBuffer(errBuf, offset: 0, index: 3)
                        enc.setBuffer(nanBuf, offset: 0, index: 4)
                        enc.setBytes(&hSize, length: 4, index: 5)
                        enc.setBytes(&aType, length: 4, index: 6)
                        enc.setBytes(&cnt, length: 4, index: 7)
                        enc.dispatchThreads(MTLSize(width: Int(testCount), height: 1, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                        enc.endEncoding()
                        cmd.commit()
                        cmd.waitUntilCompleted()
                        totalGpuMs += (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0
                    }
                }

                let errPtr = errBuf.contents().bindMemory(to: Float.self, capacity: Int(testCount))
                var sumErr: Double = 0
                var maxErr: Float = 0
                for i in 0..<Int(testCount) {
                    let e = errPtr[i]
                    sumErr += Double(e)
                    if e > maxErr { maxErr = e }
                }
                let nans = nanBuf.contents().bindMemory(to: UInt32.self, capacity: 1)[0]
                return (totalGpuMs / 10.0, Float(sumErr / Double(testCount)), maxErr, nans)
            }

            let sharpRes = benchActivation(act: .sharpSmooth, fp16Buf: self.sharpWeightsFP16)
            let reluRes  = benchActivation(act: .relu, fp16Buf: self.reluWeightsFP16)
            let bakeMs   = self.bakeAtlas(for: .sharpSmooth)

            let evalsPerSecSharp = (Double(testCount) / (sharpRes.ms / 1000.0)) / 1_000_000.0
            let evalsPerSecReLU  = (Double(testCount) / (reluRes.ms / 1000.0)) / 1_000_000.0

            DispatchQueue.main.async {
                self.appendLog("Устройство: \(self.device.name) | OS: \(ProcessInfo.processInfo.operatingSystemVersionString)")
                self.appendLog("Архитектура: Batch MLP 4->\(self.hiddenSize)->\(self.hiddenSize)->1 + 48^3 3D Voxel Cache")
                self.appendLog("Рендер 3D: Mode=\(self.renderMode.title) | Scale=\(self.resolutionScale)x | Avg GPU=\(String(format: "%.2f", self.avgGPUMs)) ms (\(String(format: "%.0f", self.currentFPS)) FPS)")
                self.appendLog(String(format: "Запекание 3 архетипов (331,776 точек) в 3D Atlas: %.2f ms", bakeMs))
                self.appendLog("--- Batch MLP Throughput (262,144 точек, Threadgroup SRAM) ---")
                self.appendLog(String(format: "[sharp_smooth] GPU: %.3f ms (%.1fM eval/s) | MAE: %.5f | MaxErr: %.4f | NaN/Inf: %d",
                                      sharpRes.ms, evalsPerSecSharp, sharpRes.mae, sharpRes.maxErr, sharpRes.nanCount))
                self.appendLog(String(format: "[ReLU]         GPU: %.3f ms (%.1fM eval/s) | MAE: %.5f | MaxErr: %.4f | NaN/Inf: %d",
                                      reluRes.ms, evalsPerSecReLU, reluRes.mae, reluRes.maxErr, reluRes.nanCount))
                if let sLoss = self.lastSharpSmoothFinalLoss {
                    self.appendLog(String(format: "Последний Train Loss (sharp_smooth): %.6f", sLoss))
                }
                if let rLoss = self.lastReLUFinalLoss {
                    self.appendLog(String(format: "Последний Train Loss (ReLU):         %.6f", rLoss))
                }
                self.appendLog("========================================")
                self.isBenchmarking = false
            }
        }
    }

    func appendLog(_ line: String) {
        let formatter = DateFormatter()
        formatter.dateFormat = "HH:mm:ss"
        let ts = formatter.string(from: Date())
        let entry = "[\(ts)] \(line)\n"
        if Thread.isMainThread {
            consoleLog += entry
        } else {
            DispatchQueue.main.async {
                self.consoleLog += entry
            }
        }
    }

    func clearLog() {
        consoleLog = ""
    }
}
