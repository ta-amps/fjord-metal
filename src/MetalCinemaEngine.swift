import Foundation
import Metal
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers

struct FrameUniforms {
    var width: UInt32
    var height: UInt32
    var time: Float
    var duration: Float
    var episode: UInt32
    var frameIndex: UInt32
    var aspect: Float
    var pad0: Float = 0.0
}

// ============================================================================
// Synthetic CPU quadtree study, independent of the GPU renderer
// ============================================================================

final class QuadNode {
    let x: Double, z: Double, size: Double, depth: Int
    var children: [QuadNode]? = nil
    init(x: Double, z: Double, size: Double, depth: Int) {
        self.x = x; self.z = z; self.size = size; self.depth = depth
    }
    var isLeaf: Bool { children == nil }
}

func syntheticAlpineCurvature(_ x: Double, _ z: Double) -> Double {
    let valley = sin(z * 0.13) * 4.2 + cos(z * 0.06) * 1.6
    let ridge = abs(x - valley)
    let raw = abs(sin(x * 0.24) * cos(z * 0.21)) + 0.5 * abs(sin(x * 0.62 + z * 0.48))
    return (0.25 + 0.75 * min(ridge / 7.5, 1.0)) * raw
}

func buildBalancedAdaptiveQuadtree(camX: Double, camZ: Double, maxDepth: Int, worldSpan: Double) -> [String: Any] {
    let t0 = CFAbsoluteTimeGetCurrent()
    let root = QuadNode(x: -worldSpan * 0.5, z: -worldSpan * 0.5, size: worldSpan, depth: 0)
    var splitCount = 0

    func subdivide(_ node: QuadNode) {
        if node.depth >= maxDepth { return }
        let cx = node.x + node.size * 0.5
        let cz = node.z + node.size * 0.5
        let dist = max(hypot(cx - camX, cz - camZ), 1.5)
        let delta = syntheticAlpineCurvature(cx, cz)
        // Classic Lindstrom/Pajarola screen-space geometric error metric rho = (size * (1 + 2.5*delta)) / dist
        let rho = (node.size * (1.0 + 2.6 * delta)) / dist
        if rho > 0.68 {
            let h = node.size * 0.5
            node.children = [
                QuadNode(x: node.x,     z: node.z,     size: h, depth: node.depth + 1),
                QuadNode(x: node.x + h, z: node.z,     size: h, depth: node.depth + 1),
                QuadNode(x: node.x,     z: node.z + h, size: h, depth: node.depth + 1),
                QuadNode(x: node.x + h, z: node.z + h, size: h, depth: node.depth + 1),
            ]
            splitCount += 1
            for ch in node.children! { subdivide(ch) }
        }
    }
    subdivide(root)

    // Collect leaves & enforce 2:1 Restricted Quadtree Balancing (Pajarola invariant: |depth(A) - depth(B)| <= 1)
    func collectLeaves(_ node: QuadNode, _ out: inout [QuadNode]) {
        if let ch = node.children {
            for c in ch { collectLeaves(c, &out) }
        } else {
            out.append(node)
        }
    }
    var balanceSplits = 0
    while true {
        var leaves: [QuadNode] = []
        collectLeaves(root, &leaves)
        var changed = false
        for lf in leaves {
            if lf.depth >= maxDepth { continue }
            // Check if any leaf touches this cell with depth >= lf.depth + 2
            let cx = lf.x + lf.size * 0.5
            let cz = lf.z + lf.size * 0.5
            let needsSplit = leaves.contains { other in
                other.depth >= lf.depth + 2 &&
                abs((other.x + other.size * 0.5) - cx) <= (lf.size * 0.5 + other.size * 0.5 + 1e-4) &&
                abs((other.z + other.size * 0.5) - cz) <= (lf.size * 0.5 + other.size * 0.5 + 1e-4)
            }
            if needsSplit && lf.isLeaf {
                let h = lf.size * 0.5
                lf.children = [
                    QuadNode(x: lf.x,     z: lf.z,     size: h, depth: lf.depth + 1),
                    QuadNode(x: lf.x + h, z: lf.z,     size: h, depth: lf.depth + 1),
                    QuadNode(x: lf.x,     z: lf.z + h, size: h, depth: lf.depth + 1),
                    QuadNode(x: lf.x + h, z: lf.z + h, size: h, depth: lf.depth + 1),
                ]
                balanceSplits += 1
                changed = true
            }
        }
        if !changed { break }
    }

    var finalLeaves: [QuadNode] = []
    collectLeaves(root, &finalLeaves)
    let elapsedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
    var maxDepthReached = 0
    var depthHist = [Int](repeating: 0, count: maxDepth + 1)
    for lf in finalLeaves {
        maxDepthReached = max(maxDepthReached, lf.depth)
        depthHist[lf.depth] += 1
    }
    let uniformGridLeaves = Int(pow(4.0, Double(maxDepthReached)))
    let compressionRatio = Double(uniformGridLeaves) / Double(max(finalLeaves.count, 1))

    return [
        "raq_2to1_balanced": [
            "leaf_nodes": finalLeaves.count,
            "triangles_at_2tri_per_leaf": finalLeaves.count * 2,
            "initial_splits": splitCount,
            "balance_2to1_repair_splits": balanceSplits,
            "max_depth_reached": maxDepthReached,
            "depth_histogram": depthHist,
            "equivalent_uniform_grid_cells": uniformGridLeaves,
            "cell_compression_ratio": round(compressionRatio * 100.0) / 100.0,
            "cpu_build_ms": round(elapsedMs * 1000.0) / 1000.0,
            "estimated_leaf_payload_kb": round(Double(finalLeaves.count * 48) / 1024.0 * 100.0) / 100.0
        ]
    ]
}

// ============================================================================
// PNG WRITER HELPER
// ============================================================================

func saveRGBAAsPNG(ptr: UnsafeRawPointer, width: Int, height: Int, path: String) throws {
    let bytesPerRow = width * 4
    let data = Data(bytes: ptr, count: bytesPerRow * height)
    guard let provider = CGDataProvider(data: data as CFData) else {
        throw NSError(domain: "MetalCinema", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed CGDataProvider"])
    }
    let cs = CGColorSpaceCreateDeviceRGB()
    let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)
    guard let cgImg = CGImage(
        width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
        bytesPerRow: bytesPerRow, space: cs, bitmapInfo: bitmapInfo,
        provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
    ) else {
        throw NSError(domain: "MetalCinema", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed CGImage"])
    }
    let url = URL(fileURLWithPath: path)
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
        throw NSError(domain: "MetalCinema", code: 3, userInfo: [NSLocalizedDescriptionKey: "Failed CGImageDestination"])
    }
    CGImageDestinationAddImage(dest, cgImg, nil)
    if !CGImageDestinationFinalize(dest) {
        throw NSError(domain: "MetalCinema", code: 4, userInfo: [NSLocalizedDescriptionKey: "Failed PNG finalize"])
    }
}

// ============================================================================
// METAL COMPUTE ENGINE
// ============================================================================

final class MetalCinemaRenderer {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let pipelines: [UInt32: MTLComputePipelineState]
    let bloomHPipeline: MTLComputePipelineState
    let postPipeline: MTLComputePipelineState

    init(shaderPath: String) throws {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else {
            throw NSError(domain: "MetalCinema", code: 10, userInfo: [NSLocalizedDescriptionKey: "Metal unavailable"])
        }
        self.device = dev
        self.queue = q
        let src = try String(contentsOfFile: shaderPath, encoding: .utf8)
        let lib = try dev.makeLibrary(source: src, options: nil)
        let names: [(UInt32, String)] = [
            (47, "ep47_alpine_quadtree_cbt_nanite"),
            (48, "ep48_obsidian_sanctuary_svdag_3dgrt_rc"),
            (49, "ep49_orbital_clouds_fjord_unified")
        ]
        var map: [UInt32: MTLComputePipelineState] = [:]
        for (ep, fnName) in names {
            guard let fn = lib.makeFunction(name: fnName) else {
                throw NSError(domain: "MetalCinema", code: 11, userInfo: [NSLocalizedDescriptionKey: "Missing kernel \(fnName)"])
            }
            map[ep] = try dev.makeComputePipelineState(function: fn)
        }
        guard let bloomHFn = lib.makeFunction(name: "bloom_extract_horiz") else {
            throw NSError(domain: "MetalCinema", code: 12, userInfo: [NSLocalizedDescriptionKey: "Missing bloom_extract_horiz"])
        }
        guard let postFn = lib.makeFunction(name: "postprocess_agx_bloom") else {
            throw NSError(domain: "MetalCinema", code: 13, userInfo: [NSLocalizedDescriptionKey: "Missing postprocess_agx_bloom"])
        }
        self.pipelines = map
        self.bloomHPipeline = try dev.makeComputePipelineState(function: bloomHFn)
        self.postPipeline = try dev.makeComputePipelineState(function: postFn)
    }

    func renderFrame(
        episode: UInt32, width: Int, height: Int, time: Float, duration: Float, frameIndex: UInt32,
        hdrTex: MTLTexture, blurHTex: MTLTexture, outBuf: MTLBuffer
    ) {
        guard let pipe = pipelines[episode], let cmd = queue.makeCommandBuffer() else { return }
        var u = FrameUniforms(
            width: UInt32(width), height: UInt32(height),
            time: time, duration: duration,
            episode: episode, frameIndex: frameIndex,
            aspect: Float(width) / Float(height)
        )
        let tg = MTLSize(width: 16, height: 16, depth: 1)
        let grid = MTLSize(width: (width + 15) / 16, height: (height + 15) / 16, depth: 1)

        // Pass 1: HDR 3D Scene Compute
        if let enc = cmd.makeComputeCommandEncoder() {
            enc.setComputePipelineState(pipe)
            enc.setTexture(hdrTex, index: 0)
            enc.setBytes(&u, length: MemoryLayout<FrameUniforms>.stride, index: 0)
            enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
            enc.endEncoding()
        }
        // Pass 2: Separable Horizontal Gaussian Bloom Extract
        if let enc = cmd.makeComputeCommandEncoder() {
            enc.setComputePipelineState(bloomHPipeline)
            enc.setTexture(hdrTex, index: 0)
            enc.setTexture(blurHTex, index: 1)
            enc.setBytes(&u, length: MemoryLayout<FrameUniforms>.stride, index: 0)
            enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
            enc.endEncoding()
        }
        // Pass 3: Separable Vertical Gaussian Bloom + ACES Filmic Tone Map + Chromatic Aberration + Grain
        if let enc = cmd.makeComputeCommandEncoder() {
            enc.setComputePipelineState(postPipeline)
            enc.setTexture(hdrTex, index: 0)
            enc.setTexture(blurHTex, index: 1)
            enc.setBuffer(outBuf, offset: 0, index: 0)
            enc.setBytes(&u, length: MemoryLayout<FrameUniforms>.stride, index: 1)
            enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
            enc.endEncoding()
        }
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    func makeResources(width: Int, height: Int) -> (MTLTexture, MTLTexture, MTLBuffer) {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba32Float, width: width, height: height, mipmapped: false
        )
        desc.usage = [.shaderWrite, .shaderRead]
        desc.storageMode = .private
        let tex = device.makeTexture(descriptor: desc)!
        let blurH = device.makeTexture(descriptor: desc)!
        let buf = device.makeBuffer(length: width * height * 4, options: .storageModeShared)!
        return (tex, blurH, buf)
    }
}

// ============================================================================
// MAIN CLI ENTRYPOINT
// ============================================================================

let args = CommandLine.arguments
let studioDir = FileManager.default.currentDirectoryPath
let shaderPath = "\(studioDir)/shaders/hyperrealism_kernels.metal"

do {
    guard args.count > 1 && ["--study", "--preview", "--render"].contains(args[1]) else {
        print("Usage: ./fjord --study | --preview | --render 47 1280 720 24 16 movie.mp4")
        exit(2)
    }
    for dir in ["renders","posters"] {
        try FileManager.default.createDirectory(atPath: studioDir + "/" + dir, withIntermediateDirectories: true)
    }
    if args[1] == "--study" {
        let tree = buildBalancedAdaptiveQuadtree(camX: 1.5, camZ: 4, maxDepth: 7, worldSpan: 128)
        let data = try JSONSerialization.data(withJSONObject: tree, options: [.prettyPrinted,.sortedKeys])
        try data.write(to: URL(fileURLWithPath: studioDir + "/renders/quadtree.json"))
        print(String(decoding: data, as: UTF8.self))
        exit(0)
    }
    let renderer = try MetalCinemaRenderer(shaderPath: shaderPath)
    print("MetalCinemaEngine initialized on GPU: \(renderer.device.name)")

    if args[1] == "--preview" {
        let w = 1280, h = 720
        let (tex, blurH, buf) = renderer.makeResources(width: w, height: h)
        let samples: [(UInt32, Float, String)] = [
            (47, 1.8,  "ep47_act1_alpine_hyperrealism.png"),
            (47, 5.8,  "ep47_act2_adaptive_quadtree_sweep.png"),
            (47, 10.2, "ep47_act3_2x2_raq_cbt_cdlod_nanite.png"),
            (48, 2.2,  "ep48_act1_obsidian_svdag_3dgrt.png"),
            (48, 6.8,  "ep48_act2_radiance_cascades_split.png"),
            (49, 2.8,  "ep49_act1_orbital_planet_cbt.png"),
            (49, 8.0,  "ep49_act2_nanovdb_cloud_canyon.png"),
            (49, 14.2, "ep49_act3_coastal_monolith_ocean.png")
        ]
        for (idx, (ep, ts, fname)) in samples.enumerated() {
            let t0 = CFAbsoluteTimeGetCurrent()
            renderer.renderFrame(episode: ep, width: w, height: h, time: ts, duration: 16.0, frameIndex: UInt32(idx), hdrTex: tex, blurHTex: blurH, outBuf: buf)
            let dtMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            let outPath = "\(studioDir)/posters/\(fname)"
            try saveRGBAAsPNG(ptr: buf.contents(), width: w, height: h, path: outPath)
            let padded = fname.padding(toLength: 42, withPad: " ", startingAt: 0)
            print("Rendered preview \(padded) | \(w)x\(h) | \(String(format: "%.1f", dtMs)) ms (\(String(format: "%.1f", 1000.0 / max(dtMs, 0.1))) FPS)")
        }
    } else if args.contains("--render"), args.count >= 8 {
        guard let ep = UInt32(args[2]), (47...49).contains(ep),
              let w = Int(args[3]), let h = Int(args[4]), (16...8192).contains(w),
              (16...8192).contains(h), w % 2 == 0, h % 2 == 0,
              let fps = Int(args[5]), (1...120).contains(fps),
              let dur = Float(args[6]), dur.isFinite, dur * Float(fps) >= 1, dur <= 600 else {
            fputs("Check the episode, dimensions, frame rate and duration.\n", stderr)
            exit(2)
        }
        let outMP4 = args[7]
        let totalFrames = Int(round(dur * Float(fps)))

        let (tex, blurH, buf) = renderer.makeResources(width: w, height: h)
        let ffmpeg = Process()
        ffmpeg.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        ffmpeg.arguments = [
            "ffmpeg", "-n", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgba", "-s", "\(w)x\(h)", "-r", "\(fps)",
            "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "14",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            outMP4
        ]
        let pipe = Pipe()
        ffmpeg.standardInput = pipe
        try ffmpeg.run()

        let fh = pipe.fileHandleForWriting
        let byteCount = w * h * 4
        let startWall = CFAbsoluteTimeGetCurrent()
        for f in 0..<totalFrames {
            let ts = Float(f) / Float(fps)
            renderer.renderFrame(episode: ep, width: w, height: h, time: ts, duration: dur, frameIndex: UInt32(f), hdrTex: tex, blurHTex: blurH, outBuf: buf)
            let frameData = Data(bytesNoCopy: buf.contents(), count: byteCount, deallocator: .none)
            fh.write(frameData)
            if (f + 1) % 60 == 0 || f == totalFrames - 1 {
                let el = CFAbsoluteTimeGetCurrent() - startWall
                let avgFps = Double(f + 1) / max(el, 0.001)
                print(String(format: "EP %u | Frame %4d/%4d | %.1fs elapsed | %.2f FPS", ep, f + 1, totalFrames, el, avgFps))
                fflush(stdout)
            }
        }
        fh.closeFile()
        ffmpeg.waitUntilExit()
        if ffmpeg.terminationStatus != 0 {
            throw NSError(domain: "MetalCinema", code: 99, userInfo: [NSLocalizedDescriptionKey: "ffmpeg exited with \(ffmpeg.terminationStatus)"])
        }
        print("SUCCESS: Wrote \(outMP4)")
    } else {
        print("Usage: MetalCinemaEngine --preview | --render <ep> <w> <h> <fps> <duration> <out.mp4>")
        exit(2)
    }
} catch {
    fputs("ERROR: \(error)\n", stderr)
    exit(1)
}
