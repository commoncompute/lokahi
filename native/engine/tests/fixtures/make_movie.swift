// Generate a three-frame movie and decode it independently through AVFoundation to RGB PPM.
import AVFoundation
import Foundation

enum FixtureError: Error { case invalid(String) }
func require(_ ok: Bool, _ message: String) throws {
    if !ok { throw FixtureError.invalid(message) }
}

let directory = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let codecName = CommandLine.arguments.dropFirst(2).first ?? "h264"
try require(["h264", "hevc"].contains(codecName), "unknown fixture codec")
let codec: AVVideoCodecType = codecName == "hevc" ? .hevc : .h264
let movie = directory.appendingPathComponent("fixture.mp4")
let width = 32, height = 32
let writer = try AVAssetWriter(outputURL: movie, fileType: .mp4)
let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
    AVVideoCodecKey: codec, AVVideoWidthKey: width, AVVideoHeightKey: height,
    AVVideoColorPropertiesKey: [AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                                AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2],
    AVVideoCompressionPropertiesKey: [AVVideoAllowFrameReorderingKey: false]
])
let pixels = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
    kCVPixelBufferWidthKey as String: width, kCVPixelBufferHeightKey as String: height
])
writer.add(input)
try require(writer.startWriting(), "start fixture writer")
writer.startSession(atSourceTime: .zero)
let colors: [[UInt8]] = [[255, 0, 0], [0, 255, 0], [0, 0, 255]]
for (index, rgb) in colors.enumerated() {
    var buffer: CVPixelBuffer?
    guard let pool = pixels.pixelBufferPool else { throw FixtureError.invalid("missing pixel buffer pool") }
    try require(CVPixelBufferPoolCreatePixelBuffer(nil, pool, &buffer) == kCVReturnSuccess, "allocate pixels")
    let frame = buffer!
    CVBufferSetAttachment(frame, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2, .shouldPropagate)
    CVBufferSetAttachment(frame, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_ITU_R_709_2, .shouldPropagate)
    CVBufferSetAttachment(frame, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, .shouldPropagate)
    CVPixelBufferLockBaseAddress(frame, [])
    for y in 0..<height {
        let row = CVPixelBufferGetBaseAddress(frame)!.advanced(by: y * CVPixelBufferGetBytesPerRow(frame))
            .assumingMemoryBound(to: UInt8.self)
        for x in 0..<width {
            row[4*x] = rgb[2]; row[4*x+1] = rgb[1]; row[4*x+2] = rgb[0]; row[4*x+3] = 255
        }
    }
    CVPixelBufferUnlockBaseAddress(frame, [])
    let deadline = Date().addingTimeInterval(10)
    while !input.isReadyForMoreMediaData {
        try require(writer.status == .writing && Date() < deadline, "fixture writer stopped accepting data")
        Thread.sleep(forTimeInterval: 0.01)
    }
    try require(pixels.append(frame, withPresentationTime: CMTime(value: Int64(index), timescale: 2)), "append frame")
}
input.markAsFinished()
let finished = DispatchSemaphore(value: 0)
writer.finishWriting { finished.signal() }
try require(finished.wait(timeout: .now() + 15) == .success && writer.status == .completed, "finish movie")

let asset = AVURLAsset(url: movie)
let reader = try AVAssetReader(asset: asset)
let tracks = asset.tracks(withMediaType: .video)
try require(tracks.count == 1, "read video track")
let output = AVAssetReaderTrackOutput(track: tracks[0], outputSettings: [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
])
reader.add(output)
try require(reader.startReading(), "start reference reader")
var index = 0
while let sample = output.copyNextSampleBuffer() {
    guard let buffer = CMSampleBufferGetImageBuffer(sample) else { throw FixtureError.invalid("missing reference frame") }
    try require(index < colors.count, "unexpected reference frame")
    var ppm = Data("P6\n\(width) \(height)\n255\n".utf8)
    CVPixelBufferLockBaseAddress(buffer, .readOnly)
    for y in 0..<height {
        let row = CVPixelBufferGetBaseAddress(buffer)!.advanced(by: y * CVPixelBufferGetBytesPerRow(buffer))
            .assumingMemoryBound(to: UInt8.self)
        for x in 0..<width {
            let rgb = [row[4*x+2], row[4*x+1], row[4*x]]
            // Colour conversion is lossy. Check the planted primary here.
            // The native feature test compares against these decoded bytes exactly.
            try require(rgb[index] > 200 && rgb[(index + 1) % 3] < 60 && rgb[(index + 2) % 3] < 60,
                        "wrong reference frame or colour channel")
            ppm.append(contentsOf: rgb)
        }
    }
    CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
    try ppm.write(to: directory.appendingPathComponent("\(index).ppm"))
    index += 1
}
try require(index == 3 && reader.status == .completed, "complete reference movie")
