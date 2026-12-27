// Syntax-check stub for Linux CI only (see Foundation.h stub).
#pragma once
#import <Foundation/Foundation.h>
typedef struct { NSUInteger width, height, depth; } MTLSize;
static inline MTLSize MTLSizeMake(NSUInteger w, NSUInteger h, NSUInteger d) { MTLSize s = {w, h, d}; return s; }
typedef NSUInteger MTLResourceOptions;
enum { MTLResourceStorageModeShared = 0, MTLResourceStorageModePrivate = 32, MTLResourceHazardTrackingModeUntracked = 256 };
typedef NSUInteger MTLDataType;
enum { MTLDataTypeInt = 29, MTLDataTypeBool = 53 };
typedef NSUInteger MTLLanguageVersion;
enum { MTLLanguageVersion3_0 = 196608 };
typedef NSUInteger MTLCommandBufferStatus;
enum { MTLCommandBufferStatusCompleted = 4 };
typedef NSUInteger MTLResourceUsage;
enum { MTLResourceUsageRead = 1 };
typedef NSUInteger MTLArgumentBuffersTier;
enum { MTLArgumentBuffersTier2 = 1 };
typedef NSUInteger MTLPipelineOption;
enum { MTLPipelineOptionNone = 0 };
typedef NSInteger MTLGPUFamily;
enum {
  MTLGPUFamilyApple7 = 1007,
  MTLGPUFamilyApple8 = 1008,
  MTLGPUFamilyApple9 = 1009,
};
@protocol MTLResource
@end
@protocol MTLBuffer <MTLResource>
- (void*)contents;
- (NSUInteger)length;
- (unsigned long long)gpuAddress;
@end
@protocol MTLFunction
@end
@protocol MTLComputePipelineState
- (NSUInteger)maxTotalThreadsPerThreadgroup;
@end
@protocol MTLComputeCommandEncoder
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state;
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index;
- (void)setBytes:(const void*)bytes length:(NSUInteger)length atIndex:(NSUInteger)index;
- (void)dispatchThreadgroups:(MTLSize)groups threadsPerThreadgroup:(MTLSize)threads;
- (void)dispatchThreads:(MTLSize)threads threadsPerThreadgroup:(MTLSize)group;
- (void)useResources:(const id<MTLResource>*)resources count:(NSUInteger)count usage:(MTLResourceUsage)usage;
- (void)endEncoding;
@end
@protocol MTLBlitCommandEncoder
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer sourceOffset:(NSUInteger)sourceOffset
              toBuffer:(id<MTLBuffer>)destinationBuffer destinationOffset:(NSUInteger)destinationOffset
                  size:(NSUInteger)size;
- (void)endEncoding;
@end
@protocol MTLCommandBuffer
- (id<MTLComputeCommandEncoder>)computeCommandEncoder;
- (id<MTLBlitCommandEncoder>)blitCommandEncoder;
- (void)encodeWaitForEvent:(id)event value:(unsigned long long)value;
- (void)encodeSignalEvent:(id)event value:(unsigned long long)value;
- (void)commit;
- (void)waitUntilCompleted;
- (MTLCommandBufferStatus)status;
- (NSError*)error;
- (double)GPUStartTime;  // CFTimeInterval
- (double)GPUEndTime;
@end
@protocol MTLSharedEvent
@end
@protocol MTLIOFileHandle
@end
typedef NSInteger MTLIOStatus;
enum { MTLIOStatusComplete = 3 };
@protocol MTLIOCommandBuffer
- (void)loadBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset size:(NSUInteger)size
      sourceHandle:(id<MTLIOFileHandle>)sourceHandle sourceHandleOffset:(NSUInteger)sourceHandleOffset;
- (void)signalEvent:(id<MTLSharedEvent>)event value:(unsigned long long)value;
- (void)waitForEvent:(id<MTLSharedEvent>)event value:(unsigned long long)value;
- (void)addCompletedHandler:(void (^)(id<MTLIOCommandBuffer>))block;
- (void)commit;
- (void)waitUntilCompleted;
- (MTLIOStatus)status;
@end
typedef NSInteger MTLIOCommandQueueType;
enum { MTLIOCommandQueueTypeConcurrent = 0 };
typedef NSInteger MTLIOPriority;
enum { MTLIOPriorityHigh = 0 };
@interface MTLIOCommandQueueDescriptor : NSObject
@property MTLIOCommandQueueType type;
@property MTLIOPriority priority;
@end
@protocol MTLIOCommandQueue
- (id<MTLIOCommandBuffer>)commandBuffer;
@end
@protocol MTLCommandQueue
- (id<MTLCommandBuffer>)commandBuffer;
@end
@interface MTLFunctionConstantValues : NSObject
- (void)setConstantValue:(const void*)value type:(MTLDataType)type atIndex:(NSUInteger)index;
@end
enum MTLMathMode { MTLMathModeSafe };
@interface MTLCompileOptions : NSObject
@property MTLLanguageVersion languageVersion;
@property MTLMathMode mathMode;
@property BOOL fastMathEnabled;
@end
@interface MTLBinaryArchiveDescriptor : NSObject
@property(retain) NSURL* url;
@end
@protocol MTLBinaryArchive
- (BOOL)addComputePipelineFunctionsWithDescriptor:(id)descriptor error:(NSError**)error;
- (BOOL)serializeToURL:(NSURL*)url error:(NSError**)error;
@end
@interface MTLComputePipelineDescriptor : NSObject
@property(retain) id<MTLFunction> computeFunction;
@property(copy) NSArray* binaryArchives;
@end
@protocol MTLLibrary
- (id<MTLFunction>)newFunctionWithName:(NSString*)name;
- (id<MTLFunction>)newFunctionWithName:(NSString*)name constantValues:(MTLFunctionConstantValues*)values error:(NSError**)error;
@end
@protocol MTLDevice
- (unsigned long long)registryID;
- (id<MTLCommandQueue>)newCommandQueue;
- (id<MTLLibrary>)newLibraryWithSource:(NSString*)source options:(MTLCompileOptions*)options error:(NSError**)error;
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)function error:(NSError**)error;
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor*)descriptor
                                                             options:(MTLPipelineOption)options
                                                          reflection:(id*)reflection
                                                               error:(NSError**)error;
- (id<MTLBinaryArchive>)newBinaryArchiveWithDescriptor:(MTLBinaryArchiveDescriptor*)descriptor error:(NSError**)error;
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options;
- (id<MTLBuffer>)newBufferWithBytes:(const void*)pointer length:(NSUInteger)length options:(MTLResourceOptions)options;
- (id<MTLBuffer>)newBufferWithBytesNoCopy:(void*)pointer length:(NSUInteger)length
                                options:(MTLResourceOptions)options deallocator:(void (^)(void*, NSUInteger))deallocator;
- (NSUInteger)maxBufferLength;
- (MTLArgumentBuffersTier)argumentBuffersSupport;
- (BOOL)hasUnifiedMemory;
- (BOOL)supportsFamily:(MTLGPUFamily)gpuFamily;
- (NSString*)name;
- (id<MTLIOCommandQueue>)newIOCommandQueueWithDescriptor:(MTLIOCommandQueueDescriptor*)descriptor error:(NSError**)error;
- (id<MTLIOFileHandle>)newIOFileHandleWithURL:(NSURL*)url error:(NSError**)error;
- (id<MTLSharedEvent>)newSharedEvent;
@end
id<MTLDevice> MTLCreateSystemDefaultDevice(void);
