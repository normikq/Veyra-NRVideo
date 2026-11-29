#pragma once
// Content dedup for hardware-decoded streams (2026-11-29).
//
// ContentDedup needs a picture number per sample. CPU frames get it from
// PictureReference (captureFramePicture, CaptureUploadFrame.h); a D3D12VA or
// D3D11VA surface has no CPU picture, so Moonlight / Remote Play / Xbox streams
// decoded on the GPU kept every sample ("no-picture") and Automatic removal
// never removed anything on them.
//
// This compares the decoded NV12/P010 surface with the last new picture on the
// GPU (GpuPictureCompare.hlsl) under the band and tolerance of PictureCompare.h
// and reads back two 32-bit counters. The decision is needed before the sample
// reaches the graph, so the CPU waits for that 8-byte result: an explicitly
// approved exception (user, 2026-11-29) to "no new readback / CPU fence wait",
// bounded by kWaitMs and taken only while content dedup runs on a hardware-
// decoded stream. The work goes to a private compute queue right behind the
// decoder fence, so the wait covers the decoder and this pass, not NR/SR/FG.
// No pixels leave the GPU; the reference pair lives in two textures.
//
// The 60->30 selector (CaptureHalfRate.h) uses the same numbers on these
// sources (2026-11-29): it compares every sample, kept or not, so it takes the
// first copy of each new picture instead of whatever sample the grid lands on.
//
// Screen / window capture (2026-11-29, user-approved extension of the same
// exception) delivers an 8-bit SDR BGRA surface that never had a CPU picture
// either; it is compared per colour component (alpha ignored) with the same
// 3-level band. HDR capture (scRGB FP16) keeps every sample until a band is measured.
//
// Unverified on hardware at the time of writing: the HEVC/H.264/AV1 noise of
// repeated stream pictures was never measured against the capture-card band
// (PictureCompare.h numbers come from the MCS T911). The verbose
// content-dedup-frame log reports over/maxDiff per sample for that measurement.
#include <windows.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>

#include "veyra/pipeline/GpuPassUtils.h"
#include "veyra/pipeline/PictureCompare.h"

struct AVFrame;

namespace veyra::pipeline {

struct HardwareSurfaceInput;

class GpuPictureCompare {
public:
    // Upper bound of one CPU wait. A miss loses only this sample's number: it
    // is kept and the next sample starts a new reference.
    static constexpr DWORD kWaitMs = 50;
    // Band in 8-bit levels. The capture-card band (PictureCompare.h, 3 levels)
    // is far too narrow for encoded pictures. Field runs 2026-11-29, a 30 fps
    // PS5 game streamed by ProsperoSunshine and captured from the Moonlight
    // window at 2560x1440 60 Hz, with the 30 fps cadence as ground truth
    // (a sample between two new pictures is a repeat):
    //  - 3 levels: no sample ever repeated (repeats differ 4-7 levels in
    //    500-2000 components of a still picture).
    //  - 8 levels: about 16% of repeats stayed new (repeat maxDiff median 14,
    //    99th percentile 40; new pictures median 250 in ~949k components).
    //  - 16 levels (181 s, 10436 samples): 234 of 3944 repeat slots kept, 0 of
    //    3791 new slots dropped, 31 kept per second for the 30 fps game; 24
    //    levels would have removed only 7 more of those 234.
    static constexpr unsigned kBandLevels = 16;

    explicit GpuPictureCompare(unsigned space = 3) : sequence_(space) {}
    ~GpuPictureCompare() { close(); }
    GpuPictureCompare(const GpuPictureCompare&) = delete;
    GpuPictureCompare& operator=(const GpuPictureCompare&) = delete;

    // frame: AV_PIX_FMT_D3D12 (surface inside the AVFrame) or AV_PIX_FMT_D3D11
    // (surface in `hardwareSurface`, as EnhanceGraph::process): NV12/P010 from a
    // hardware decoder, or the BGRA8/RGBA8 surface of screen / window capture. False: no
    // picture number for this sample (other formats, failure, a late result);
    // the caller keeps the sample as before.
    bool observe(ID3D12Device* device, const AVFrame* frame, const HardwareSurfaceInput* hardwareSurface,
                 PictureReference::Result& out);
    // The next sample is a new picture.
    void reset() { sequence_.reset(); }
    // Releases every GPU object after the last submission completed (bounded).
    void close();

    double lastWaitMs() const { return lastWaitMs_; }
    bool disabled() const { return disabled_; }

private:
    bool prepare(ID3D12Device* device, DXGI_FORMAT format, unsigned width, unsigned height);
    bool createDevice(ID3D12Device* device);
    bool setupDevice(ID3D12Device* device);
    bool idle();

    ComPtr<ID3D12Device> device_;
    ComPtr<ID3D12CommandQueue> queue_;
    ComPtr<ID3D12CommandAllocator> allocator_;
    ComPtr<ID3D12GraphicsCommandList> list_;
    ComPtr<ID3D12Fence> fence_;
    HANDLE event_ = nullptr;
    uint64_t submitted_ = 0;
    ComputePass pass_, rgbPass_; // NV12/P010 planes; 8-bit SDR capture (BGRA8/RGBA8)
    DescriptorStager stager_;
    StateTracker states_;
    // Reference and candidate swap roles: textures[reference_] hold the last new picture.
    std::array<ComPtr<ID3D12Resource>, 2> luma_, chroma_;
    ComPtr<ID3D12Resource> counters_, zeros_, readback_;
    unsigned reference_ = 0;
    DXGI_FORMAT format_ = DXGI_FORMAT_UNKNOWN;
    unsigned width_ = 0, height_ = 0;
    PictureCountSequence sequence_;
    AVFrame* inFlight_ = nullptr; // a timed-out sample whose surface the queue may still read
    double lastWaitMs_ = 0;
    bool disabled_ = false, loggedFormat_ = false;
};

} // namespace veyra::pipeline
