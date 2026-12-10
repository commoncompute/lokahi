#import <AVFoundation/AVFoundation.h>
#import <CoreVideo/CoreVideo.h>
#import <Metal/Metal.h>
#import <VideoToolbox/VideoToolbox.h>

#include <cmath>
#include <filesystem>
#include <map>

#include "common.h"
#include "video_ingest.h"

namespace lokahi {
namespace {

template<class T> struct OwnedCF {
  T value = nullptr;
  OwnedCF() = default;
  OwnedCF(const OwnedCF&) = delete;
  OwnedCF& operator=(const OwnedCF&) = delete;
  ~OwnedCF() { if (value) CFRelease(value); }
};

void check(OSStatus status, const char* operation) {
  LK_CHECK(status == noErr, std::string("video: ") + operation + " failed (" + std::to_string(status) + ")");
}

// VideoToolbox produces an IOSurface. The BGRA Metal view addresses the
// same pixels. Only selected frames are copied into the RGB vision interface.
Image read_surface(CVPixelBufferRef frame, CVMetalTextureCacheRef cache, id<MTLCommandQueue> queue, int width, int height) {
  LK_CHECK(CVPixelBufferGetIOSurface(frame) && CVPixelBufferGetPixelFormatType(frame) == kCVPixelFormatType_32BGRA &&
           CVPixelBufferGetWidth(frame) == static_cast<size_t>(width) &&
           CVPixelBufferGetHeight(frame) == static_cast<size_t>(height), "unexpected decoded video surface");
  OwnedCF<CVMetalTextureRef> view;
  check(CVMetalTextureCacheCreateTextureFromImage(nullptr, cache, frame, nullptr, MTLPixelFormatBGRA8Unorm,
                                                  width, height, 0, &view.value), "map IOSurface to Metal");
  id<MTLTexture> texture = CVMetalTextureGetTexture(view.value);
  LK_CHECK(texture, "missing IOSurface Metal texture");
  const size_t stride = align_up(static_cast<size_t>(width) * 4, 256);
  const size_t total = stride * height;
  id<MTLBuffer> buffer = [queue.device newBufferWithLength:total options:MTLResourceStorageModeShared];
  LK_CHECK(buffer, "cannot allocate video readback");
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
  [blit copyFromTexture:texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
            sourceSize:MTLSizeMake(width, height, 1) toBuffer:buffer destinationOffset:0
            destinationBytesPerRow:stride destinationBytesPerImage:total];
  [blit endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  LK_CHECK(cb.status == MTLCommandBufferStatusCompleted, "GPU video surface readback failed");
  const auto* bgra = static_cast<const uint8_t*>(buffer.contents);
  Image image{width, height, std::vector<uint8_t>(3 * static_cast<size_t>(width) * height)};
  for (int y = 0; y < height; ++y) {
    const auto* scanline = bgra + stride * y;
    auto* rgb = image.rgb.data() + static_cast<size_t>(y) * width * 3;
    for (int x = 0; x < width; ++x) {
      rgb[3 * x] = scanline[4 * x + 2];
      rgb[3 * x + 1] = scanline[4 * x + 1];
      rgb[3 * x + 2] = scanline[4 * x];
    }
  }
  return image;
}

}  // namespace

// The native CLI is synchronous. Keep the synchronous AVFoundation track
// accessors here so the reader and decoder stay on one worker thread.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
std::vector<MovieFrame> read_movie(const std::string& path, size_t max_frames, size_t max_pixels, int sample_fps) {
  @autoreleasepool {
    LK_CHECK(max_frames && max_pixels && sample_fps >= 0, "invalid video sampling limits");
    LK_CHECK(std::filesystem::is_regular_file(path), "video input must be a local regular file");
    NSURL* url = [NSURL fileURLWithPath:[NSFileManager.defaultManager stringWithFileSystemRepresentation:path.c_str()
                                                                                                  length:path.size()]];
    auto* asset = [AVURLAsset URLAssetWithURL:url options:@{AVURLAssetReferenceRestrictionsKey:
                                                               @(AVAssetReferenceRestrictionForbidAll)}];
    NSArray<AVAssetTrack*>* tracks = [asset tracksWithMediaType:AVMediaTypeVideo];
    LK_CHECK(tracks.count == 1, "video file needs a single video track");
    AVAssetTrack* track = tracks.firstObject;
    LK_CHECK(CGAffineTransformIsIdentity(track.preferredTransform), "rotated video tracks require display normalization");
    NSError* error = nil;
    AVAssetReader* reader = [[AVAssetReader alloc] initWithAsset:asset error:&error];
    auto* output = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:track outputSettings:nil];
    output.alwaysCopiesSampleData = NO;
    LK_CHECK(reader && [reader canAddOutput:output], "cannot read local video track");
    [reader addOutput:output];
    LK_CHECK([reader startReading], "video reader could not start");
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    LK_CHECK(queue, "missing Metal video device");
    OwnedCF<CVMetalTextureCacheRef> textures;
    check(CVMetalTextureCacheCreate(nullptr, nullptr, device, nullptr, &textures.value),
          "create Metal texture cache");
    OwnedCF<VTDecompressionSessionRef> decoder;
    const CMTime start = track.timeRange.start;
    const auto earlier = [](CMTime a, CMTime b) { return CMTimeCompare(a, b) < 0; };
    std::map<CMTime, MovieFrame, decltype(earlier)> frames(earlier);
    size_t retained = 0;
    constexpr size_t max_rgb_bytes = 256 * 1024 * 1024;
    auto decode = [&](CMSampleBufferRef sample) {
      auto format = CMSampleBufferGetFormatDescription(sample);
      LK_CHECK(format, "missing compressed video format");
      const auto codec = CMFormatDescriptionGetMediaSubType(format);
      LK_CHECK(codec == kCMVideoCodecType_H264 || codec == kCMVideoCodecType_HEVC, "video requires H.264 or HEVC");
      const auto dim = CMVideoFormatDescriptionGetDimensions(format);
      LK_CHECK(dim.width > 0 && dim.height > 0 && static_cast<size_t>(dim.width) <= max_pixels / dim.height,
               "video frame exceeds pixel limit");
      // Validate the RGB shape before asking the hardware to allocate its surfaces.
      LK_CHECK(static_cast<size_t>(dim.width) <= max_rgb_bytes / 3 / static_cast<size_t>(dim.height),
               "video frame exceeds RGB staging budget");
      if (!decoder.value) {
        NSDictionary* spec = @{(__bridge NSString*)kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder:@YES};
        NSDictionary* attrs = @{(__bridge NSString*)kCVPixelBufferPixelFormatTypeKey:@(kCVPixelFormatType_32BGRA),
                                (__bridge NSString*)kCVPixelBufferMetalCompatibilityKey:@YES,
                                (__bridge NSString*)kCVPixelBufferIOSurfacePropertiesKey:@{}};
        check(VTDecompressionSessionCreate(nullptr, format, (__bridge CFDictionaryRef)spec,
                                           (__bridge CFDictionaryRef)attrs, nullptr, &decoder.value),
              "create required hardware decoder");
      }
      LK_CHECK(VTDecompressionSessionCanAcceptFormatDescription(decoder.value, format), "video format changed");
      __block OSStatus decoded = -1;
      __block CVPixelBufferRef pixels = nullptr;
      __block CMTime presentation = kCMTimeInvalid;
      VTDecodeInfoFlags info = 0;
      const OSStatus status = VTDecompressionSessionDecodeFrameWithOutputHandler(decoder.value, sample, 0, &info,
          ^(OSStatus s, VTDecodeInfoFlags, CVImageBufferRef image, CMTime pts, CMTime) {
            decoded = s;
            if (image) pixels = CVPixelBufferRetain(image);
            presentation = pts;
          });
      OwnedCF<CVPixelBufferRef> surface;
      surface.value = pixels;
      check(status, "dispatch compressed frame");
      check(decoded, "decode frame");
      LK_CHECK(surface.value && !(info & kVTDecodeInfo_FrameDropped), "video decoder dropped a frame");
      const CMTime relative = CMTimeSubtract(presentation, start);
      const double seconds = CMTimeGetSeconds(relative);
      LK_CHECK(std::isfinite(seconds) && seconds >= 0, "invalid video presentation timestamp");
      const CMTime key = sample_fps ? CMTimeConvertScale(relative, sample_fps, kCMTimeRoundingMethod_RoundTowardNegativeInfinity)
                                    : relative;
      auto found = frames.find(key);
      size_t replaced = 0;
      if (found != frames.end()) {
        LK_CHECK(sample_fps, "duplicate video presentation timestamp");
        if (found->second.seconds <= seconds) return;
        replaced = found->second.image.rgb.size();
      }
      const size_t bytes = static_cast<size_t>(dim.width) * dim.height * 3;
      LK_CHECK(replaced || frames.size() < max_frames, "video exceeds selected frame limit");
      LK_CHECK(bytes <= max_rgb_bytes - retained, "video exceeds RGB staging budget");
      frames.insert_or_assign(key, MovieFrame{read_surface(surface.value, textures.value, queue, dim.width, dim.height), seconds});
      retained += bytes;
      retained -= replaced;
    };
    while (true) {
      @autoreleasepool {
        OwnedCF<CMSampleBufferRef> batch;
        batch.value = [output copyNextSampleBuffer];
        if (!batch.value) break;
        const auto n = CMSampleBufferGetNumSamples(batch.value);
        if (n == 1) {
          decode(batch.value);
        } else {
          for (CMItemCount i = 0; i < n; ++i) {
            OwnedCF<CMSampleBufferRef> one;
            check(CMSampleBufferCopySampleBufferForRange(nullptr, batch.value, CFRangeMake(i, 1), &one.value),
                  "split compressed samples");
            decode(one.value);
          }
        }
      }
    }
    LK_CHECK(reader.status == AVAssetReaderStatusCompleted && decoder.value, "incomplete or empty video track");
    OwnedCF<CFTypeRef> hardware;
    check(VTSessionCopyProperty(decoder.value, kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder,
                                nullptr, &hardware.value), "query hardware decoder");
    LK_CHECK(hardware.value && CFEqual(hardware.value, kCFBooleanTrue), "hardware video decode was not confirmed");
    std::vector<MovieFrame> ordered;
    ordered.reserve(frames.size());
    for (auto& entry : frames) ordered.push_back(std::move(entry.second));
    return ordered;
  }
}
#pragma clang diagnostic pop
}  // namespace lokahi
