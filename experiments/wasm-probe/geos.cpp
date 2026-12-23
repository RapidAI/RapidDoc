#include "geos_c.h"
#include <cstdio>
int main() {
    auto ctx = GEOS_init_r();
    auto a = GEOSGeom_createRectangle_r(ctx, 0, 0, 10, 10);
    auto b = GEOSGeom_createRectangle_r(ctx, 5, 5, 15, 15);
    auto overlap = GEOSIntersection_r(ctx, a, b);
    auto combined = GEOSUnion_r(ctx, a, b);
    double i = 0, u = 0;
    bool ok = GEOSArea_r(ctx, overlap, &i) && GEOSArea_r(ctx, combined, &u);
    GEOSGeom_destroy_r(ctx, combined);
    GEOSGeom_destroy_r(ctx, overlap);
    GEOSGeom_destroy_r(ctx, b);
    GEOSGeom_destroy_r(ctx, a);
    GEOS_finish_r(ctx);
    if (!ok || i != 25 || u != 175) return 1;
    std::puts("GEOS OK 25 175");
}
