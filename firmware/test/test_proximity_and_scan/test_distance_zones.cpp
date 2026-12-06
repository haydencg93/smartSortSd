#include "sensors/distance_zones.h"
#include <cassert>
#include <cstdio>

int main() {
    using namespace proximity;
    ZoneTracker z;
    assert(z.zone() == Zone::Standby);
    assert(!z.update(23.0f, 100));
    assert(z.update(23.0f, 500));
    assert(z.zone() == Zone::Welcome);
    assert(!z.update(11.0f, 700));
    assert(z.update(11.0f, 1100));
    assert(z.zone() == Zone::Camera);
    // 12-14 inch hysteresis keeps camera open even with small echoes jitter.
    assert(!z.update(13.0f, 1300));
    assert(z.zone() == Zone::Camera);
    // Single bad echo cannot force exit.
    assert(!z.update(-1.0f, 1500));
    assert(z.zone() == Zone::Camera);
    assert(!z.update(15.0f, 1650));
    assert(z.update(15.0f, 2100));
    assert(z.zone() == Zone::Welcome);
    assert(!z.update(27.0f, 2400));
    assert(z.update(27.0f, 2800));
    assert(z.zone() == Zone::Standby);
    assert(!z.update(9.0f, 2900));
    assert(z.update(9.0f, 3400));
    assert(z.zone() == Zone::Camera);
    assert(!z.update(-1.0f, 3600));
    assert(!z.update(-1.0f, 4900));
    assert(!z.update(-1.0f, 5100));
    assert(z.update(-1.0f, 5500));
    assert(z.zone() == Zone::Standby);
}
