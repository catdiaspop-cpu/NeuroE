import SwiftUI
import MetalKit

struct MetalViewportView: UIViewRepresentable {
    @ObservedObject var engine: NeuralEngineManager

    func makeCoordinator() -> Coordinator {
        Coordinator(engine: engine)
    }

    func makeUIView(context: Context) -> MTKView {
        let mtkView = MTKView()
        mtkView.device = engine.device
        mtkView.delegate = context.coordinator
        mtkView.framebufferOnly = false
        mtkView.colorPixelFormat = .bgra8Unorm
        mtkView.preferredFramesPerSecond = 60
        mtkView.isPaused = false
        mtkView.enableSetNeedsDisplay = false

        let pan = UIPanGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.handlePan(_:)))
        mtkView.addGestureRecognizer(pan)

        let pinch = UIPinchGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.handlePinch(_:)))
        mtkView.addGestureRecognizer(pinch)

        return mtkView
    }

    func updateUIView(_ uiView: MTKView, context: Context) {
        let nativeScale = UIScreen.main.nativeScale
        let targetScale = CGFloat(engine.resolutionScale) * nativeScale
        if abs(uiView.contentScaleFactor - targetScale) > 0.05 {
            uiView.contentScaleFactor = targetScale
        }
    }

    final class Coordinator: NSObject, MTKViewDelegate {
        let engine: NeuralEngineManager
        private var lastPanPoint: CGPoint = .zero
        private var initialPinchDist: Float = 5.4

        init(engine: NeuralEngineManager) {
            self.engine = engine
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

        func draw(in view: MTKView) {
            guard let drawable = view.currentDrawable,
                  let cmdBuffer = engine.commandQueue.makeCommandBuffer() else {
                return
            }

            engine.encodeRender(to: drawable.texture, commandBuffer: cmdBuffer)
            cmdBuffer.present(drawable)
            cmdBuffer.commit()
        }

        @objc func handlePan(_ gesture: UIPanGestureRecognizer) {
            let translation = gesture.translation(in: gesture.view)
            if gesture.state == .began {
                lastPanPoint = .zero
            }
            let dx = Float(translation.x - lastPanPoint.x)
            let dy = Float(translation.y - lastPanPoint.y)
            lastPanPoint = translation

            engine.cameraYaw -= dx * 0.008
            engine.cameraPitch = max(-0.15, min(1.35, engine.cameraPitch + dy * 0.008))
        }

        @objc func handlePinch(_ gesture: UIPinchGestureRecognizer) {
            if gesture.state == .began {
                initialPinchDist = engine.cameraDist
            }
            let scale = Float(gesture.scale)
            engine.cameraDist = max(2.2, min(11.0, initialPinchDist / max(scale, 0.2)))
        }
    }
}
