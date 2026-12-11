import SwiftUI
import UIKit

struct ContentView: View {
    @StateObject private var engine = NeuralEngineManager()
    @State private var selectedTab: Int = 0

    var body: some View {
        TabView(selection: $selectedTab) {
            RenderTabView(engine: engine)
                .tabItem {
                    Label("Рендер 3D", systemImage: "cube.transparent")
                }
                .tag(0)

            TrainingTabView(engine: engine)
                .tabItem {
                    Label("Обучение GPU", systemImage: "cpu")
                }
                .tag(1)

            ConsoleTabView(engine: engine)
                .tabItem {
                    Label("Консоль", systemImage: "terminal")
                }
                .tag(2)
        }
        .preferredColorScheme(.dark)
    }
}

// MARK: - TAB 1: 3D VIEWPORT & HUD
struct RenderTabView: View {
    @ObservedObject var engine: NeuralEngineManager

    var body: some View {
        ZStack(alignment: .top) {
            MetalViewportView(engine: engine)
                .ignoresSafeArea(edges: .top)

            VStack(spacing: 8) {
                // Top Telemetry Bar
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(String(format: "%.0f FPS  |  GPU: %.2f ms", engine.currentFPS, engine.avgGPUMs))
                            .font(.system(.caption, design: .monospaced).bold())
                            .foregroundColor(.green)
                        Text("19 инстансов • MLP 4→\(engine.hiddenSize)→\(engine.hiddenSize)→1 (FP16)")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundColor(.white.opacity(0.8))
                    }
                    Spacer()
                    Button(action: {
                        engine.cameraYaw = 0.65
                        engine.cameraPitch = 0.38
                        engine.cameraDist = 5.4
                    }) {
                        Image(systemName: "arrow.counterclockwise")
                            .font(.caption.bold())
                            .padding(8)
                            .background(Color.white.opacity(0.15))
                            .clipShape(Circle())
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(.ultraThinMaterial)
                .cornerRadius(12)

                // Geometry Source Switcher (Analytical vs sharp_smooth vs ReLU)
                Picker("Режим", selection: $engine.renderMode) {
                    ForEach(RenderModeOption.allCases) { mode in
                        Text(mode.title).tag(mode)
                    }
                }
                .pickerStyle(.segmented)
                .background(Color.black.opacity(0.65))
                .cornerRadius(8)

                Spacer()

                // Bottom Quick Controls
                VStack(spacing: 8) {
                    HStack {
                        Text("Масштаб рендера:")
                            .font(.caption2)
                            .foregroundColor(.secondary)
                        Spacer()
                        Picker("Scale", selection: $engine.resolutionScale) {
                            Text("0.5x").tag(Float(0.5))
                            Text("0.75x").tag(Float(0.75))
                            Text("1.0x").tag(Float(1.0))
                        }
                        .pickerStyle(.segmented)
                        .frame(width: 180)
                    }

                    HStack {
                        Toggle("Вращение солнца", isOn: $engine.autoRotate)
                            .font(.caption2)
                        if !engine.autoRotate {
                            Slider(value: $engine.sunAngle, in: 0...Float.pi * 2)
                        }
                    }
                }
                .padding(10)
                .background(.ultraThinMaterial)
                .cornerRadius(12)
            }
            .padding(.horizontal, 12)
            .padding(.top, 8)
            .padding(.bottom, 12)
        }
    }
}

// MARK: - TAB 2: LIVE GPU TRAINING
struct TrainingTabView: View {
    @ObservedObject var engine: NeuralEngineManager

    var body: some View {
        NavigationView {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    // Hyperparameters Card
                    VStack(alignment: .leading, spacing: 12) {
                        Text("Параметры микро-сети (Metal Compute FP32 → FP16)")
                            .font(.headline)

                        Picker("Активация", selection: $engine.selectedTrainActivation) {
                            ForEach(ActivationOption.allCases) { act in
                                Text(act.title).tag(act)
                            }
                        }
                        .pickerStyle(.segmented)
                        .disabled(engine.isTraining)

                        HStack {
                            Text("Нейронов в слое:")
                                .font(.subheadline)
                            Spacer()
                            Picker("Hidden", selection: $engine.hiddenSize) {
                                Text("16").tag(16)
                                Text("24").tag(24)
                                Text("32").tag(32)
                            }
                            .pickerStyle(.segmented)
                            .frame(width: 160)
                            .disabled(engine.isTraining)
                        }

                        HStack {
                            Text("Макс. шагов: \(engine.targetSteps)")
                                .font(.subheadline)
                            Spacer()
                            Stepper("", value: $engine.targetSteps, in: 500...10000, step: 500)
                                .labelsHidden()
                                .disabled(engine.isTraining)
                        }
                    }
                    .padding()
                    .background(Color(UIColor.secondarySystemBackground))
                    .cornerRadius(12)

                    // Action Buttons
                    HStack(spacing: 12) {
                        Button(action: {
                            if engine.isTraining {
                                engine.stopTraining()
                            } else {
                                engine.startTraining()
                            }
                        }) {
                            HStack {
                                Image(systemName: engine.isTraining ? "stop.fill" : "play.fill")
                                Text(engine.isTraining ? "Остановить" : "Обучить и применить")
                                    .bold()
                            }
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 12)
                            .background(engine.isTraining ? Color.red : Color.blue)
                            .foregroundColor(.white)
                            .cornerRadius(10)
                        }
                    }

                    // Live Training Progress & Loss Chart
                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
                            Text("Шаг: \(engine.currentStep) / \(engine.targetSteps)")
                                .font(.system(.subheadline, design: .monospaced))
                            Spacer()
                            Text(String(format: "%.0f шаг/с", engine.stepsPerSecond))
                                .font(.system(.caption, design: .monospaced))
                                .foregroundColor(.secondary)
                        }

                        ProgressView(value: Double(engine.currentStep), total: Double(max(engine.targetSteps, 1)))

                        HStack {
                            Text(String(format: "Текущий Loss: %.6f", engine.currentLoss))
                                .font(.system(.title3, design: .monospaced).bold())
                                .foregroundColor(engine.currentLoss < 0.005 ? .green : .orange)
                            Spacer()
                        }

                        // Lightweight Custom Loss Curve View (Zero external dependencies)
                        LossCurveCanvas(
                            sharpPoints: engine.sharpSmoothLossHistory,
                            reluPoints: engine.reluLossHistory
                        )
                        .frame(height: 160)
                        .background(Color.black.opacity(0.6))
                        .cornerRadius(8)

                        HStack(spacing: 16) {
                            Label("sharp_smooth", systemImage: "circle.fill")
                                .font(.caption)
                                .foregroundColor(.cyan)
                            Label("ReLU", systemImage: "circle.fill")
                                .font(.caption)
                                .foregroundColor(.orange)
                        }
                    }
                    .padding()
                    .background(Color(UIColor.secondarySystemBackground))
                    .cornerRadius(12)

                    // Summary Comparison
                    if engine.lastSharpSmoothFinalLoss != nil || engine.lastReLUFinalLoss != nil {
                        VStack(alignment: .leading, spacing: 6) {
                            Text("Итоги сравнения:")
                                .font(.subheadline.bold())
                            if let s = engine.lastSharpSmoothFinalLoss {
                                Text(String(format: "• sharp_smooth Final Loss: %.6f", s))
                                    .font(.system(.caption, design: .monospaced))
                                    .foregroundColor(.cyan)
                            }
                            if let r = engine.lastReLUFinalLoss {
                                Text(String(format: "• ReLU Final Loss:         %.6f", r))
                                    .font(.system(.caption, design: .monospaced))
                                    .foregroundColor(.orange)
                            }
                        }
                        .padding()
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color(UIColor.secondarySystemBackground))
                        .cornerRadius(12)
                    }
                }
                .padding()
            }
            .navigationTitle("Обучение на GPU")
            .navigationBarTitleDisplayMode(.inline)
        }
    }
}

struct LossCurveCanvas: View {
    let sharpPoints: [LossPoint]
    let reluPoints: [LossPoint]

    var body: some View {
        GeometryReader { geo in
            Canvas { context, size in
                let allPts = sharpPoints + reluPoints
                guard !allPts.isEmpty else { return }

                let maxStep = max(allPts.map { $0.step }.max() ?? 1, 1)
                let maxLoss = max(min(allPts.map { $0.loss }.max() ?? 0.2, 0.35), 0.005)

                func drawSeries(_ pts: [LossPoint], color: Color) {
                    guard pts.count > 1 else { return }
                    var path = Path()
                    for (idx, pt) in pts.enumerated() {
                        let x = CGFloat(pt.step) / CGFloat(maxStep) * size.width
                        let clampedLoss = min(pt.loss, maxLoss)
                        let y = size.height - (CGFloat(clampedLoss) / CGFloat(maxLoss) * (size.height - 12)) - 6
                        if idx == 0 {
                            path.move(to: CGPoint(x: x, y: y))
                        } else {
                            path.addLine(to: CGPoint(x: x, y: y))
                        }
                    }
                    context.stroke(path, with: .color(color), lineWidth: 2.0)
                }

                drawSeries(reluPoints, color: .orange)
                drawSeries(sharpPoints, color: .cyan)
            }
        }
    }
}

// MARK: - TAB 3: CONSOLE & BENCHMARKS
struct ConsoleTabView: View {
    @ObservedObject var engine: NeuralEngineManager
    @State private var copiedBanner: Bool = false

    var body: some View {
        NavigationView {
            VStack(spacing: 12) {
                HStack(spacing: 10) {
                    Button(action: {
                        engine.runFullDiagnostics()
                    }) {
                        HStack {
                            Image(systemName: "speedometer")
                            Text(engine.isBenchmarking ? "Тест идёт..." : "Запустить тест GPU")
                                .bold()
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 10)
                        .background(engine.isBenchmarking ? Color.gray : Color.green)
                        .foregroundColor(.black)
                        .cornerRadius(8)
                    }
                    .disabled(engine.isBenchmarking)

                    Button(action: {
                        UIPasteboard.general.string = engine.consoleLog
                        copiedBanner = true
                        DispatchQueue.main.asyncAfter(deadline: .now() + 2) {
                            copiedBanner = false
                        }
                    }) {
                        HStack {
                            Image(systemName: "doc.on.doc")
                            Text(copiedBanner ? "Скопировано!" : "Копировать лог")
                        }
                        .padding(.vertical, 10)
                        .padding(.horizontal, 12)
                        .background(Color.blue)
                        .foregroundColor(.white)
                        .cornerRadius(8)
                    }
                }
                .padding(.horizontal)

                ScrollView {
                    Text(engine.consoleLog)
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundColor(.green)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(10)
                }
                .background(Color.black)
                .cornerRadius(10)
                .padding(.horizontal)
                .padding(.bottom, 8)
            }
            .padding(.top, 8)
            .navigationTitle("Консоль и замеры")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button("Очистить") {
                        engine.clearLog()
                    }
                }
            }
        }
    }
}
