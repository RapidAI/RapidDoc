#include <cstddef>
#include <cstdint>
#include <cstdio>
extern "C" std::ptrdiff_t rd_seal_offset(const std::int64_t*, std::size_t, double, std::int64_t*, std::size_t) noexcept;
int main() {
    std::int64_t box[] = {0,0,100,0,100,100,0,100}, result[128];
    auto n = rd_seal_offset(box, 4, 5, result, 64);
    if(n < 4 || n > 64) return 1;
    std::int64_t lo = 100, hi = 0;
    for(int i=0; i<n*2; ++i) {
        if(result[i]<lo) lo=result[i];
        if(result[i]>hi) hi=result[i];
    }
    if(lo!=-5 || hi!=105) return 2;
    std::printf("SEAL OK %d\n", static_cast<int>(n));
}
