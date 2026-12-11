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
        case .neuralSharpSmooth: return "sharp_smooth (FP16)"
        case .neuralReLU: return "ReLU (FP16)"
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
    // Metal Core
    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    private var renderPipeline: MTLComputePipelineState!
    private var genDatasetPipeline: MTLComputePipelineState!
    private var trainBatchPipeline: MTLComputePipelineState!
    private var adamStepPipeline: MTLComputePipelineState!
    private var benchmarkPipeline: MTLComputePipelineState!

    // Scene & Camera State
    @Published var renderMode: RenderModeOption = .analytical
    @Published var resolutionScale: Float = 0.75
    @Published var sunAngle: Float = 0.75
    @Published var autoRotate: Bool = true
    @Published var hiddenSize: Int = 24

    // Live Render Metrics
    @Published var currentFPS: Double = 60.0
    @Published var lastGPUMs: Double = 0.0
    @Published var avgGPUMs: Double = 0.0

    // Training State
    @Published var selectedTrainActivation: ActivationOption = .sharpSmooth
    @Published var targetSteps: Int = 2000
    @Published var learningRate: Float = 0.008
    @Published var isTraining: Bool = false
    @Published var currentStep: Int = 0
    @Published var currentLoss: Float = 1.0
    @Published var stepsPerSecond: Double = 0.0
    @Published var sharpSmoothLossHistory: [LossPoint] = []
    @Published var reluLossHistory: [LossPoint] = []
    @Published var lastSharpSmoothFinalLoss: Float? = nil
    @Published var lastReLUFinalLoss: Float? = nil

    // Diagnostics & Console Log
    @Published var consoleLog: String = ""
    @Published var isBenchmarking: Bool = false

    // Camera Orbit
    var cameraYaw: Float = 0.65
    var cameraPitch: Float = 0.38
    var cameraDist: Float = 5.4

    // Buffers
    private var instanceBuffer: MTLBuffer!
    private var instanceCount: Int = 0

    // Dual Weight Sets (so user can switch between trained sharp_smooth and trained ReLU instantly!)
    private var sharpWeightsFP32: MTLBuffer!
    private var sharpWeightsFP16: MTLBuffer!
    private var reluWeightsFP32: MTLBuffer!
    private var reluWeightsFP16: MTLBuffer!

    // Optimizer Buffers
    private var gradBuffer: MTLBuffer!
    private var mBuffer: MTLBuffer!
    private var vBuffer: MTLBuffer!
    private var batchLossBuffer: MTLBuffer!

    // Dataset Buffers (32,768 points)
    private let datasetSize: Int = 32768
    private var datasetInputs: MTLBuffer!
    private var datasetTargets: MTLBuffer!

    private var frameTimeHistory: [Double] = []
    private var startTime: CFTimeInterval = CACurrentMediaTime()
    private var trainingTimer: DispatchSourceTimer?

    init() {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let queue = dev.makeCommandQueue() else {
            fatalError("Metal is not supported on this device")
        }
        self.device = dev
        self.commandQueue = queue

        setupPipelines()
        setupBuffers()
        buildComplexScene()
        generateDatasetOnGPU()
        appendLog("Инициализация завершена. GPU: \(device.name)")
        appendLog("Unified Memory: \(device.hasUnifiedMemory ? "Да" : "Нет"), Max Threadgroup Mem: \(device.maxThreadgroupMemoryLength / 1024) KB")
    }

    private func setupPipelines() {
        guard let library = device.makeDefaultLibrary() else {
            fatalError("Failed to load default Metal library")
        }

        func makeCompute(_ name: String) -> MTLComputePipelineState {
            guard let fn = library.makeFunction(name: name) else {
                fatalError("Missing Metal kernel: \(name)")
            }
            do {
                return try device.makeComputePipelineState(function: fn)
            } catch {
                fatalError("Pipeline error for \(name): \(error)")
            }
        }

        renderPipeline = makeCompute("renderNeuralScene")
        genDatasetPipeline = makeCompute("generateTrainingDataset")
        trainBatchPipeline = makeCompute("trainBatchAccumulateGrads")
        adamStepPipeline = makeCompute("adamStepAndQuantizeFP16")
        benchmarkPipeline = makeCompute("benchmarkMLPThroughput")
    }

    private func setupBuffers() {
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

        initializeWeights(fp32Buf: sharpWeightsFP32, fp16Buf: sharpWeightsFP16, isPeriodic: true)
        initializeWeights(fp32Buf: reluWeightsFP32, fp16Buf: reluWeightsFP16, isPeriodic: false)
    }

    func initializeWeights(fp32Buf: MTLBuffer, fp16Buf: MTLBuffer, isPeriodic: Bool) {
        let ptr32 = fp32Buf.contents().bindMemory(to: Float.self, capacity: 1249)
        let ptr16 = fp16Buf.contents().bindMemory(to: UInt16.self, capacity: 1249)

        // Deterministic Xavier/SIREN-like initialization
        var seed: UInt64 = isPeriodic ? 133742 : 987654
        func nextRand() -> Float {
            seed = seed &* 6364136223846793005 &+ 1442695040888963407
            let u = Float((seed >> 33)) / Float(UInt32.max)
            return u * 2.0 - 1.0
        }

        // Layer 1 (w1: 0..127, b1: 128..159)
        let scale1: Float = isPeriodic ? 2.4 : 0.65
        for i in 0..<128 {
            ptr32[i] = nextRand() * scale1
        }
        for i in 128..<160 {
            ptr32[i] = nextRand() * 0.25
        }

        // Layer 2 (w2: 160..1183, b2: 1184..1215)
        let scale2: Float = isPeriodic ? 0.45 : 0.35
        for i in 160..<1184 {
            ptr32[i] = nextRand() * scale2
        }
        for i in 1184..<1216 {
            ptr32[i] = 0.05
        }

        // Layer 3 (w3: 1216..1247, b3: 1248)
        for i in 1216..<1248 {
            ptr32[i] = nextRand() * 0.18
        }
        ptr32[1248] = 0.15

        // Sync FP16
        for i in 0..<1249 {
            ptr16[i] = Float16(ptr32[i]).bitPattern
        }
    }

    private func buildComplexScene() {
        // Architectural temple / mechanical sanctuary composed of 19 instanced neural master-blocks
        // Uses all 3 latent archetypes (-1.0 Gear, 0.0 Chamfered Arch, +1.0 Crystal Monolith)
        var list: [InstanceData] = []

        // Central Hero Sanctuary Tower (stacked 2 levels)
        list.append(InstanceData(position: SIMD3<Float>(0, -0.35, 0), scale: 1.05, rotY: 0.0, latentCode: 0.0, materialID: 2, pad: 0))
        list.append(InstanceData(position: SIMD3<Float>(0, 0.88, 0), scale: 0.72, rotY: 0.785, latentCode: 1.0, materialID: 3, pad: 0))

        // Inner Ring of 6 Mechanical Gear-Nodes
        for i in 0..<6 {
            let angle = Float(i) * (.pi * 2.0 / 6.0)
            let r: Float = 1.95
            let pos = SIMD3<Float>(cos(angle) * r, -0.52, sin(angle) * r)
            list.append(InstanceData(position: pos, scale: 0.78, rotY: angle, latentCode: -1.0, materialID: 1, pad: 0))
        }

        // Outer Colonnade of 12 Tall Architectural Pillars (base + capital)
        for i in 0..<6 {
            let angle = Float(i) * (.pi * 2.0 / 6.0) + 0.52
            let r: Float = 3.25
            let posBase = SIMD3<Float>(cos(angle) * r, -0.55, sin(angle) * r)
            let posTop  = SIMD3<Float>(cos(angle) * r, 0.48, sin(angle) * r)
            list.append(InstanceData(position: posBase, scale: 0.72, rotY: -angle, latentCode: 0.0, materialID: 1, pad: 0))
            list.append(InstanceData(position: posTop, scale: 0.58, rotY: angle * 0.5, latentCode: 1.0, materialID: 2, pad: 0))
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

        let grid = MTLSize(width: datasetSize, height: 1, depth: 1)
        let tg = MTLSize(width: min(256, genDatasetPipeline.maxTotalThreadsPerThreadgroup), height: 1, depth: 1)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    // MARK: - Live GPU Training Loop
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

        if act == .sharpSmooth {
            sharpSmoothLossHistory.removeAll()
            renderMode = .neuralSharpSmooth
        } else {
            reluLossHistory.removeAll()
            renderMode = .neuralReLU
        }

        appendLog("Старт обучения [\(act.title)] | Hidden=\(hiddenSize) | Шагов=\(targetSteps) | LR=\(learningRate)")
        let trainStart = CACurrentMediaTime()

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self = self else { return }
            let batchSize: Int32 = 2048
            let stepsPerCommit = 25
            var step: Int32 = 0

            while self.isTraining && step < Int32(self.targetSteps) {
                guard let cmd = self.commandQueue.makeCommandBuffer() else { break }
                let lossPtr = self.batchLossBuffer.contents().bindMemory(to: Float.self, capacity: 1)
                lossPtr[0] = 0.0

                for _ in 0..<stepsPerCommit {
                    if step >= Int32(self.targetSteps) { break }
                    lossPtr[0] = 0.0

                    var params = TrainParams(
                        hiddenSize: Int32(self.hiddenSize),
                        activationType: Int32(act.rawValue),
                        batchSize: batchSize,
                        stepIndex: step,
                        learningRate: self.learningRate * pow(0.9992, Float(step)),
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

                        let grid = MTLSize(width: Int(batchSize), height: 1, depth: 1)
                        let tg = MTLSize(width: 256, height: 1, depth: 1)
                        enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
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

                        let grid = MTLSize(width: 1249, height: 1, depth: 1)
                        let tg = MTLSize(width: 256, height: 1, depth: 1)
                        enc2.dispatchThreads(grid, threadsPerThreadgroup: tg)
                        enc2.endEncoding()
                    }

                    step += 1
                }

                cmd.commit()
                cmd.waitUntilCompleted()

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

                if latestLoss < 0.00035 && step > 300 {
                    break
                }
            }

            let finalLoss = self.batchLossBuffer.contents().bindMemory(to: Float.self, capacity: 1)[0]
            let totalTime = CACurrentMediaTime() - trainStart

            DispatchQueue.main.async {
                self.isTraining = false
                if act == .sharpSmooth {
                    self.lastSharpSmoothFinalLoss = finalLoss
                } else {
                    self.lastReLUFinalLoss = finalLoss
                }
                self.appendLog(String(format: "Готово [\(act.title)]: %d шагов за %.2f сек (%.0f шаг/с) | Final Loss = %.6f", step, totalTime, Double(step)/totalTime, finalLoss))
            }
        }
    }

    func stopTraining() {
        isTraining = false
    }

    // MARK: - Render Frame Encode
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
            gridResolution: 32
        )

        let activeFP16 = (renderMode == .neuralReLU) ? reluWeightsFP16! : sharpWeightsFP16!
        let fp16Stride = MemoryLayout<UInt16>.stride

        // Offsets inside FP16 buffer:
        // w1: 0, b1: 128, w2: 160, b2: 1184, w3: 1216, b3: 1248
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(renderPipeline)
        enc.setTexture(texture, index: 0)
        enc.setBytes(&uniforms, length: MemoryLayout<RenderUniforms>.stride, index: 0)
        enc.setBuffer(instanceBuffer, offset: 0, index: 1)
        enc.setBuffer(activeFP16, offset: 0 * fp16Stride, index: 2)
        enc.setBuffer(activeFP16, offset: 128 * fp16Stride, index: 3)
        enc.setBuffer(activeFP16, offset: 160 * fp16Stride, index: 4)
        enc.setBuffer(activeFP16, offset: 1184 * fp16Stride, index: 5)
        enc.setBuffer(activeFP16, offset: 1216 * fp16Stride, index: 6)
        enc.setBuffer(activeFP16, offset: 1248 * fp16Stride, index: 7)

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
        appendLog("ЗАПУСК ПОЛНОЙ ДИАГНОСТИКИ GPU И НЕЙРО-ЯДРА")

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self = self else { return }

            let testCount: UInt32 = 262144 // 256K points per dispatch
            let errBuf = self.device.makeBuffer(length: Int(testCount) * MemoryLayout<Float>.stride, options: .storageModeShared)!
            let nanBuf = self.device.makeBuffer(length: MemoryLayout<UInt32>.stride, options: .storageModeShared)!

            func benchActivation(act: ActivationOption, fp16Buf: MTLBuffer) -> (ms: Double, mae: Float, maxErr: Float, nanCount: UInt32) {
                nanBuf.contents().bindMemory(to: UInt32.self, capacity: 1)[0] = 0
                let fp16Stride = MemoryLayout<UInt16>.stride
                var hSize = Int32(self.hiddenSize)
                var aType = Int32(act.rawValue)
                var cnt = testCount

                // Warmup
                if let cmd = self.commandQueue.makeCommandBuffer(),
                   let enc = cmd.makeComputeCommandEncoder() {
                    enc.setComputePipelineState(self.benchmarkPipeline)
                    enc.setBuffer(self.datasetInputs, offset: 0, index: 0)
                    enc.setBuffer(self.datasetTargets, offset: 0, index: 1)
                    enc.setBuffer(fp16Buf, offset: 0 * fp16Stride, index: 2)
                    enc.setBuffer(fp16Buf, offset: 128 * fp16Stride, index: 3)
                    enc.setBuffer(fp16Buf, offset: 160 * fp16Stride, index: 4)
                    enc.setBuffer(fp16Buf, offset: 1184 * fp16Stride, index: 5)
                    enc.setBuffer(fp16Buf, offset: 1216 * fp16Stride, index: 6)
                    enc.setBuffer(fp16Buf, offset: 1248 * fp16Stride, index: 7)
                    enc.setBuffer(errBuf, offset: 0, index: 8)
                    enc.setBuffer(nanBuf, offset: 0, index: 9)
                    enc.setBytes(&hSize, length: 4, index: 10)
                    enc.setBytes(&aType, length: 4, index: 11)
                    enc.setBytes(&cnt, length: 4, index: 12)
                    enc.dispatchThreads(MTLSize(width: Int(testCount), height: 1, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    enc.endEncoding()
                    cmd.commit()
                    cmd.waitUntilCompleted()
                }

                // Timed run (10 iterations = 2.62M MLP evaluations)
                var totalGpuMs = 0.0
                for _ in 0..<10 {
                    if let cmd = self.commandQueue.makeCommandBuffer(),
                       let enc = cmd.makeComputeCommandEncoder() {
                        enc.setComputePipelineState(self.benchmarkPipeline)
                        enc.setBuffer(self.datasetInputs, offset: 0, index: 0)
                        enc.setBuffer(self.datasetTargets, offset: 0, index: 1)
                        enc.setBuffer(fp16Buf, offset: 0 * fp16Stride, index: 2)
                        enc.setBuffer(fp16Buf, offset: 128 * fp16Stride, index: 3)
                        enc.setBuffer(fp16Buf, offset: 160 * fp16Stride, index: 4)
                        enc.setBuffer(fp16Buf, offset: 1184 * fp16Stride, index: 5)
                        enc.setBuffer(fp16Buf, offset: 1216 * fp16Stride, index: 6)
                        enc.setBuffer(fp16Buf, offset: 1248 * fp16Stride, index: 7)
                        enc.setBuffer(errBuf, offset: 0, index: 8)
                        enc.setBuffer(nanBuf, offset: 0, index: 9)
                        enc.setBytes(&hSize, length: 4, index: 10)
                        enc.setBytes(&aType, length: 4, index: 11)
                        enc.setBytes(&cnt, length: 4, index: 12)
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

            let evalsPerSecSharp = (Double(testCount) / (sharpRes.ms / 1000.0)) / 1_000_000.0
            let evalsPerSecReLU  = (Double(testCount) / (reluRes.ms / 1000.0)) / 1_000_000.0

            DispatchQueue.main.async {
                self.appendLog("Устройство: \(self.device.name) | OS: \(ProcessInfo.processInfo.operatingSystemVersionString)")
                self.appendLog("Архитектура MLP: 4 -> \(self.hiddenSize) -> \(self.hiddenSize) -> 1 (FP16 half)")
                self.appendLog("Текущий рендер: Mode=\(self.renderMode.title) | Scale=\(self.resolutionScale)x | Avg GPU=\(String(format: "%.2f", self.avgGPUMs)) ms")
                self.appendLog("--- Тест 262,144 точек на GPU (FP16) ---")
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
