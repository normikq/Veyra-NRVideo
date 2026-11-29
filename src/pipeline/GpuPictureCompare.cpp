#include "veyra/pipeline/GpuPictureCompare.h"

#include <bit>
#include <chrono>
#include <cstring>
#include <format>
#include <vector>

#include "veyra/Log.h"
#include "veyra/pipeline/FramePacket.h"

extern "C" {
#include <libavutil/frame.h>
#include <libavutil/hwcontext_d3d12va.h>
#include <libavutil/pixfmt.h>
}

namespace veyra::pipeline {
namespace {
// Descriptor sets, one per reference parity: current luma/chroma SRV (staged per
// sample), reference luma/chroma SRV, candidate luma/chroma UAV, counters UAV.
constexpr UINT kSetSlots = 7;
constexpr UINT kCounterBytes = 8;

// Screen / window capture delivers one 8-bit SDR plane (GpuPictureCompareRgb.hlsl).
bool rgbFormat(DXGI_FORMAT format) { return format == DXGI_FORMAT_B8G8R8A8_UNORM || format == DXGI_FORMAT_R8G8B8A8_UNORM; }

struct Surface {
    ID3D12Resource* texture = nullptr;
    UINT slice = 0;
    ID3D12Fence* waitFence = nullptr;
    uint64_t waitValue = 0;
};

bool surfaceOf(const AVFrame* frame, const HardwareSurfaceInput* hardwareSurface, Surface& out) {
    if (!frame) return false;
    if (frame->format == AV_PIX_FMT_D3D12) {
        const auto* d3d = reinterpret_cast<const AVD3D12VAFrame*>(frame->data[0]);
        if (!d3d || !d3d->texture) return false;
        out = {d3d->texture, UINT(d3d->subresource_index), d3d->sync_ctx.fence, d3d->sync_ctx.fence_value};
        return true;
    }
    if (frame->format == AV_PIX_FMT_D3D11) {
        if (!hardwareSurface || !hardwareSurface->present()) return false;
        out = {hardwareSurface->texture, hardwareSurface->subresourceIndex, hardwareSurface->waitFence, hardwareSurface->waitValue};
        return true;
    }
    return false;
}

void planeSrv(const D3D12_RESOURCE_DESC& desc, UINT slice, UINT plane, DXGI_FORMAT format, D3D12_SHADER_RESOURCE_VIEW_DESC& srv) {
    srv = {};
    srv.Format = format;
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    if (desc.DepthOrArraySize > 1) {
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        srv.Texture2DArray.MipLevels = 1;
        srv.Texture2DArray.FirstArraySlice = slice;
        srv.Texture2DArray.ArraySize = 1;
        srv.Texture2DArray.PlaneSlice = plane;
    } else {
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Texture2D.MipLevels = 1;
        srv.Texture2D.PlaneSlice = plane;
    }
}

ComPtr<ID3D12Resource> makeBuffer(ID3D12Device* device, D3D12_HEAP_TYPE heap, UINT64 size, D3D12_RESOURCE_FLAGS flags,
                                  D3D12_RESOURCE_STATES state) {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = heap;
    D3D12_RESOURCE_DESC bd{};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Width = size; bd.Height = 1; bd.DepthOrArraySize = 1; bd.MipLevels = 1;
    bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; bd.Flags = flags;
    ComPtr<ID3D12Resource> r;
    const HRESULT hr = device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, state, nullptr, IID_PPV_ARGS(&r));
    if (FAILED(hr)) veyra::log::error("gpu-dedup", std::format("buffer alloc size={} heap={} hr=0x{:X}", size, int(heap), unsigned(hr)));
    return r;
}
}

bool GpuPictureCompare::idle() {
    if (!fence_ || fence_->GetCompletedValue() >= submitted_) return true;
    if (!event_ || FAILED(fence_->SetEventOnCompletion(submitted_, event_))) return false;
    return WaitForSingleObject(event_, kWaitMs) == WAIT_OBJECT_0;
}

void GpuPictureCompare::close() {
    // A submission still running keeps the queue's references alive only while
    // the objects exist: wait a bounded time, then release in reverse order.
    if (!idle()) veyra::log::warn("gpu-dedup", "closing with an unfinished comparison");
    av_frame_free(&inFlight_);
    readback_.Reset(); zeros_.Reset(); counters_.Reset();
    for (auto& t : chroma_) t.Reset();
    for (auto& t : luma_) t.Reset();
    states_ = {};
    stager_ = {};
    pass_ = {};
    rgbPass_ = {};
    list_.Reset(); allocator_.Reset(); fence_.Reset(); queue_.Reset(); device_.Reset();
    if (event_) { CloseHandle(event_); event_ = nullptr; }
    submitted_ = 0;
    format_ = DXGI_FORMAT_UNKNOWN; width_ = height_ = 0;
    sequence_.reset();
}

bool GpuPictureCompare::createDevice(ID3D12Device* device) {
    close();
    if (!setupDevice(device)) { close(); return false; }
    return true;
}

bool GpuPictureCompare::setupDevice(ID3D12Device* device) {
    device_ = device;
    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    HRESULT hr = device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue_));
    if (SUCCEEDED(hr)) hr = device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&allocator_));
    if (SUCCEEDED(hr)) hr = device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, allocator_.Get(), nullptr, IID_PPV_ARGS(&list_));
    if (SUCCEEDED(hr)) hr = list_->Close();
    if (SUCCEEDED(hr)) hr = device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_));
    if (SUCCEEDED(hr)) { event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr); if (!event_) hr = HRESULT_FROM_WIN32(GetLastError()); }
    if (FAILED(hr)) { veyra::log::error("gpu-dedup", std::format("queue setup hr=0x{:X}", unsigned(hr))); return false; }
    queue_->SetName(L"Veyra content dedup compare");
    std::vector<uint8_t> cs;
    std::vector<uint8_t> rgb;
    if (!pass_.loadShader("GpuPictureCompare.dxil", cs) || !pass_.create(device, cs, 2 * kSetSlots, 4, 3, 8) ||
        !rgbPass_.loadShader("GpuPictureCompareRgb.dxil", rgb) || !rgbPass_.create(device, rgb, 2 * kSetSlots, 4, 3, 8) ||
        !stager_.initialize(device, 8)) {
        veyra::log::error("gpu-dedup", "compare pass setup failed");
        return false;
    }
    counters_ = makeBuffer(device, D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    zeros_ = makeBuffer(device, D3D12_HEAP_TYPE_UPLOAD, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    readback_ = makeBuffer(device, D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    if (!counters_ || !zeros_ || !readback_) return false;
    void* mapped = nullptr;
    if (FAILED(zeros_->Map(0, nullptr, &mapped)) || !mapped) return false;
    std::memset(mapped, 0, 256);
    zeros_->Unmap(0, nullptr);
    for (UINT set = 0; set < 2; ++set) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
        uav.Format = DXGI_FORMAT_R32_TYPELESS;
        uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        uav.Buffer.NumElements = 256 / 4;
        uav.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        device->CreateUnorderedAccessView(counters_.Get(), nullptr, &uav, cpuHandleOf(pass_, set * kSetSlots + 6));
        device->CreateUnorderedAccessView(counters_.Get(), nullptr, &uav, cpuHandleOf(rgbPass_, set * kSetSlots + 6));
    }
    return true;
}

bool GpuPictureCompare::prepare(ID3D12Device* device, DXGI_FORMAT format, unsigned width, unsigned height) {
    if (device != device_.Get() && !createDevice(device)) { disabled_ = true; return false; }
    if (format == format_ && width == width_ && height == height_) return true;
    if (!idle()) return false;
    if (rgbFormat(format)) {
        // One RGBA8 reference pair; the source channel order (BGRA or RGBA) is
        // the same on both sides of every comparison, so it never matters.
        constexpr DXGI_FORMAT kRgb = DXGI_FORMAT_R8G8B8A8_UNORM;
        for (UINT i = 0; i < 2; ++i) {
            chroma_[i].Reset();
            luma_[i] = makeTexture(device, width, height, kRgb, true);
            if (!luma_[i]) { format_ = DXGI_FORMAT_UNKNOWN; disabled_ = true; return false; }
            states_.set(luma_[i].Get(), D3D12_RESOURCE_STATE_COMMON);
        }
        for (UINT set = 0; set < 2; ++set) {
            const UINT base = set * kSetSlots;
            D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
            srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            srv.Texture2D.MipLevels = 1;
            srv.Format = kRgb;
            stager_.stageSrv(luma_[set].Get(), &srv, rgbPass_.heap.Get(), base + 2);
            makeUav(device, luma_[1 - set].Get(), kRgb, cpuHandleOf(rgbPass_, base + 4));
        }
        format_ = format; width_ = width; height_ = height; reference_ = 0;
        sequence_.reset();
        veyra::log::info("gpu-dedup", std::format("capture-surface picture compare {}x{} RGB8 (SDR)", width, height));
        return true;
    }
    const bool deep = format == DXGI_FORMAT_P010;
    const DXGI_FORMAT lumaFormat = deep ? DXGI_FORMAT_R16_UNORM : DXGI_FORMAT_R8_UNORM;
    const DXGI_FORMAT chromaFormat = deep ? DXGI_FORMAT_R16G16_UNORM : DXGI_FORMAT_R8G8_UNORM;
    const unsigned chromaWidth = (width + 1) / 2, chromaHeight = (height + 1) / 2;
    for (UINT i = 0; i < 2; ++i) {
        luma_[i] = makeTexture(device, width, height, lumaFormat, true);
        chroma_[i] = makeTexture(device, chromaWidth, chromaHeight, chromaFormat, true);
        if (!luma_[i] || !chroma_[i]) { format_ = DXGI_FORMAT_UNKNOWN; disabled_ = true; return false; }
        // New allocations start in COMMON; this also overwrites any entry a
        // released texture left at the same address. The counters keep theirs.
        states_.set(luma_[i].Get(), D3D12_RESOURCE_STATE_COMMON);
        states_.set(chroma_[i].Get(), D3D12_RESOURCE_STATE_COMMON);
    }
    // Set s: textures[s] are the reference (SRV), textures[1 - s] the candidate (UAV).
    for (UINT set = 0; set < 2; ++set) {
        const UINT base = set * kSetSlots;
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Texture2D.MipLevels = 1;
        srv.Format = lumaFormat;
        stager_.stageSrv(luma_[set].Get(), &srv, pass_.heap.Get(), base + 2);
        srv.Format = chromaFormat;
        stager_.stageSrv(chroma_[set].Get(), &srv, pass_.heap.Get(), base + 3);
        makeUav(device, luma_[1 - set].Get(), lumaFormat, cpuHandleOf(pass_, base + 4));
        makeUav(device, chroma_[1 - set].Get(), chromaFormat, cpuHandleOf(pass_, base + 5));
    }
    format_ = format; width_ = width; height_ = height; reference_ = 0;
    sequence_.reset();
    veyra::log::info("gpu-dedup", std::format("hardware-surface picture compare {}x{} {}", width, height, deep ? "P010" : "NV12"));
    return true;
}

bool GpuPictureCompare::observe(ID3D12Device* device, const AVFrame* frame, const HardwareSurfaceInput* hardwareSurface,
                                PictureReference::Result& out) {
    lastWaitMs_ = 0;
    if (disabled_ || !device || !frame || frame->width <= 0 || frame->height <= 0) return false;
    Surface surface;
    if (!surfaceOf(frame, hardwareSurface, surface)) return false;
    const auto desc = surface.texture->GetDesc();
    const bool rgb = rgbFormat(desc.Format);
    if (desc.Format != DXGI_FORMAT_NV12 && desc.Format != DXGI_FORMAT_P010 && !rgb) {
        // HDR capture (scRGB FP16) has no measured band yet: kept as before.
        if (!loggedFormat_) veyra::log::info("gpu-dedup", std::format("surface format {} is not NV12/P010/RGB8; samples are kept", unsigned(desc.Format)));
        loggedFormat_ = true;
        return false;
    }
    const unsigned width = unsigned(frame->width), height = unsigned(frame->height);
    if (desc.Width < width || desc.Height < height) return false;
    // A result that missed its wait is still owned by the queue: skip until it lands.
    if (fence_ && fence_->GetCompletedValue() < submitted_) { sequence_.reset(); return false; }
    av_frame_free(&inFlight_);
    if (!prepare(device, desc.Format, width, height)) return false;

    if (FAILED(allocator_->Reset()) || FAILED(list_->Reset(allocator_.Get(), nullptr))) {
        veyra::log::error("gpu-dedup", "command list reset failed; samples are kept");
        disabled_ = true;
        return false;
    }
    const bool deep = desc.Format == DXGI_FORMAT_P010;
    const ComputePass& pass = rgb ? rgbPass_ : pass_;
    const UINT base = reference_ * kSetSlots;
    D3D12_SHADER_RESOURCE_VIEW_DESC srv;
    if (rgb) {
        planeSrv(desc, surface.slice, 0, desc.Format, srv);
        stager_.stageSrv(surface.texture, &srv, pass.heap.Get(), base + 0);
    } else {
        planeSrv(desc, surface.slice, 0, deep ? DXGI_FORMAT_R16_UNORM : DXGI_FORMAT_R8_UNORM, srv);
        stager_.stageSrv(surface.texture, &srv, pass.heap.Get(), base + 0);
        planeSrv(desc, surface.slice, 1, deep ? DXGI_FORMAT_R16G16_UNORM : DXGI_FORMAT_R8G8_UNORM, srv);
        stager_.stageSrv(surface.texture, &srv, pass.heap.Get(), base + 1);
    }

    // The decoder / capture surface rests in COMMON between users (EnhanceGraph
    // returns it there). It gets no explicit barrier here: a decoder pool is one array
    // texture whose every subresource EnhanceGraph transitions on its own queue
    // while it may still read an earlier slice. Implicit promotion COMMON ->
    // NON_PIXEL_SHADER_RESOURCE (allowed for any texture) is a read state that
    // may coexist with reads on another queue, and it decays back to COMMON
    // when this list completes.
    auto* list = list_.Get();
    states_.transition(list, counters_.Get(), D3D12_RESOURCE_STATE_COPY_DEST);
    list->CopyBufferRegion(counters_.Get(), 0, zeros_.Get(), 0, kCounterBytes);
    states_.transition(list, counters_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    const unsigned candidate = 1 - reference_;
    states_.transition(list, luma_[reference_].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    if (!rgb) states_.transition(list, chroma_[reference_].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    states_.transition(list, luma_[candidate].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (!rgb) states_.transition(list, chroma_[candidate].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // kBandLevels on the 8-bit scale; P010 stores 10 bits << 6 (16 levels -> 4096).
    const unsigned band = deep ? ((kBandLevels * 1023u + 127u) / 255u) << 6 : kBandLevels;
    const unsigned storedPerLevel = deep ? 256u : 1u;
    const unsigned chromaWidth = (width + 1) / 2, chromaHeight = (height + 1) / 2;
    for (unsigned plane = 0; plane < (rgb ? 1u : 2u); ++plane) {
        const float constants[8] = {std::bit_cast<float>(width), std::bit_cast<float>(height),
            std::bit_cast<float>(chromaWidth), std::bit_cast<float>(chromaHeight),
            deep ? 65535.0f : 255.0f, std::bit_cast<float>(band), std::bit_cast<float>(plane), 0.0f};
        pass.bind(list, constants, gpuHandleOf(pass, base).ptr, gpuHandleOf(pass, base + 4).ptr);
        list->Dispatch(((plane ? chromaWidth : width) + 15) / 16, ((plane ? chromaHeight : height) + 15) / 16, 1);
    }
    states_.uavBarrier(list, counters_.Get());
    states_.transition(list, counters_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->CopyBufferRegion(readback_.Get(), 0, counters_.Get(), 0, kCounterBytes);
    // Every list starts the counters from COMMON, whatever buffer decay does.
    states_.transition(list, counters_.Get(), D3D12_RESOURCE_STATE_COMMON);
    if (FAILED(list->Close())) {
        veyra::log::error("gpu-dedup", "command list close failed; samples are kept");
        disabled_ = true;
        return false;
    }

    const auto start = std::chrono::steady_clock::now();
    if (surface.waitFence && FAILED(queue_->Wait(surface.waitFence, surface.waitValue))) {
        veyra::log::error("gpu-dedup", "decoder fence wait failed; samples are kept");
        disabled_ = true;
        return false;
    }
    ID3D12CommandList* lists[] = {list};
    queue_->ExecuteCommandLists(1, lists);
    if (FAILED(queue_->Signal(fence_.Get(), ++submitted_))) { disabled_ = true; return false; }
    const bool landed = idle();
    lastWaitMs_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (!landed) {
        // The candidate may still be written: nothing it holds is trusted. The
        // queue may still read the decoder surface, so its frame (and with it
        // the pool surface) stays referenced until the fence passes.
        sequence_.reset();
        inFlight_ = av_frame_clone(frame);
        veyra::log::warn("gpu-dedup", std::format("comparison missed {} ms; sample kept", kWaitMs));
        if (FAILED(device->GetDeviceRemovedReason())) disabled_ = true;
        return false;
    }

    uint32_t counts[2]{};
    const D3D12_RANGE readRange{0, kCounterBytes};
    void* mapped = nullptr;
    if (FAILED(readback_->Map(0, &readRange, &mapped)) || !mapped) { sequence_.reset(); return false; }
    std::memcpy(counts, mapped, sizeof(counts));
    const D3D12_RANGE noWrite{0, 0};
    readback_->Unmap(0, &noWrite);

    const uint64_t components = rgb ? 3ull * width * height : uint64_t(width) * height + 2ull * chromaWidth * chromaHeight;
    out = sequence_.observe(counts[0], counts[1], components, storedPerLevel);
    // A new picture: the candidate just written becomes the reference.
    if (!out.repeat) reference_ = candidate;
    return true;
}

} // namespace veyra::pipeline
