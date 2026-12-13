// Syntax-check stub for Linux CI only (see Foundation.h stub).
#pragma once
#import <Foundation/Foundation.h>
#include <stdint.h>
enum { OBJC_ASSOCIATION_RETAIN_NONATOMIC = 1 };
void objc_setAssociatedObject(id object, const void* key, id value, uintptr_t policy);
