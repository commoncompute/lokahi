// Syntax-check stub for Linux CI only: declares the Foundation surface the
// engine uses so clang can parse Objective-C++ without Apple SDKs.
#pragma once
#include <stddef.h>
typedef unsigned long NSUInteger;
typedef long NSInteger;
#if defined(__OBJC_BOOL_IS_BOOL) && __OBJC_BOOL_IS_BOOL
typedef bool BOOL;
#else
typedef signed char BOOL;
#endif
#define nil nullptr
@interface NSObject
+ (instancetype)new;
@end
@interface NSString : NSObject
+ (instancetype)stringWithUTF8String:(const char*)s;
- (const char*)UTF8String;
- (NSString*)stringByAppendingString:(NSString*)s;
@end
@interface NSURL : NSObject
+ (instancetype)fileURLWithPath:(NSString*)path;
@end
@interface NSArray : NSObject
+ (instancetype)arrayWithObject:(id)anObject;
@end
@interface NSError : NSObject
- (NSString*)localizedDescription;
@end
