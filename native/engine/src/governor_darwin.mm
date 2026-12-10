#import <Foundation/Foundation.h>

#include "governor.h"

namespace lokahi::detail {

ThermalState sample_darwin_thermal_state() {
  @autoreleasepool {
    switch ([[NSProcessInfo processInfo] thermalState]) {
      case NSProcessInfoThermalStateNominal:
        return ThermalState::nominal;
      case NSProcessInfoThermalStateFair:
        return ThermalState::fair;
      case NSProcessInfoThermalStateSerious:
        return ThermalState::serious;
      case NSProcessInfoThermalStateCritical:
        return ThermalState::critical;
    }
    return ThermalState::nominal;
  }
}

}  // namespace lokahi::detail
