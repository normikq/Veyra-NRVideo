// Content dedup for hardware-decoded streams (GpuPictureCompare.h, 2026-11-29).
// One plane of the decoded NV12/P010 surface against the same plane of the last
// new picture: counts components more than `band` stored units off and the
// largest difference, and copies the plane into the candidate reference (which
// becomes the reference when the CPU decides the sample is a new picture).
// Units are the stored ones, as PictureCompare.h: 8-bit levels for NV12,
// 16-bit words (10 bits << 6) for P010. UNORM reads round-trip exactly.
cbuffer Params : register(b0) {
    uint width; uint height; uint chromaWidth; uint chromaHeight;
    float scale; uint band; uint plane; uint pad0;
};
Texture2D<float> currentLuma : register(t0);
Texture2D<float2> currentChroma : register(t1);
Texture2D<float> referenceLuma : register(t2);
Texture2D<float2> referenceChroma : register(t3);
RWTexture2D<float> candidateLuma : register(u0);
RWTexture2D<float2> candidateChroma : register(u1);
// [0] components beyond the band, [4] largest difference (stored unit).
RWByteAddressBuffer counters : register(u2);

uint stored(float v) { return uint(v * scale + 0.5); }
uint difference(float a, float b) { const uint x = stored(a), y = stored(b); return x > y ? x - y : y - x; }

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint over = 0, peak = 0;
    if (plane == 0) {
        if (id.x < width && id.y < height) {
            const float c = currentLuma[id.xy];
            candidateLuma[id.xy] = c;
            const uint d = difference(c, referenceLuma[id.xy]);
            over = d > band ? 1u : 0u;
            peak = d;
        }
    } else if (id.x < chromaWidth && id.y < chromaHeight) {
        const float2 c = currentChroma[id.xy];
        candidateChroma[id.xy] = c;
        const float2 r = referenceChroma[id.xy];
        const uint du = difference(c.x, r.x), dv = difference(c.y, r.y);
        over = (du > band ? 1u : 0u) + (dv > band ? 1u : 0u);
        peak = max(du, dv);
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
