// Content dedup for screen / window capture (GpuPictureCompare.h, 2026-11-29).
// The single-plane 8-bit SDR capture surface (BGRA8 / RGBA8) against the last
// new picture: counts colour components (alpha ignored) more than `band` 8-bit
// levels off and the largest difference, and copies the picture into the
// candidate reference. Same register layout as GpuPictureCompare.hlsl so both
// variants share one descriptor arrangement (t1, t3, u1 unused here).
cbuffer Params : register(b0) {
    uint width; uint height; uint pad0; uint pad1;
    float scale; uint band; uint pad2; uint pad3;
};
Texture2D<float4> current : register(t0);
Texture2D<float4> reference : register(t2);
RWTexture2D<float4> candidate : register(u0);
// [0] components beyond the band, [4] largest difference (8-bit levels).
RWByteAddressBuffer counters : register(u2);

uint stored(float v) { return uint(saturate(v) * scale + 0.5); }
uint difference(float a, float b) { const uint x = stored(a), y = stored(b); return x > y ? x - y : y - x; }

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint over = 0, peak = 0;
    if (id.x < width && id.y < height) {
        const float4 c = current[id.xy];
        candidate[id.xy] = c;
        const float4 r = reference[id.xy];
        const uint dr = difference(c.r, r.r), dg = difference(c.g, r.g), db = difference(c.b, r.b);
        over = (dr > band ? 1u : 0u) + (dg > band ? 1u : 0u) + (db > band ? 1u : 0u);
        peak = max(dr, max(dg, db));
    }
    // Out-of-range lanes contribute zero; every lane reaches the wave reduction.
    const uint total = WaveActiveSum(over);
    const uint top = WaveActiveMax(peak);
    if (WaveIsFirstLane()) {
        uint previous;
        if (total) counters.InterlockedAdd(0, total, previous);
        if (top) counters.InterlockedMax(4, top, previous);
    }
}
