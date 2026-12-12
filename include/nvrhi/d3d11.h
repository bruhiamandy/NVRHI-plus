/*
* Copyright (c) 2014-2021, NVIDIA CORPORATION. All rights reserved.
*
* Permission is hereby granted, free of charge, to any person obtaining a
* copy of this software and associated documentation files (the "Software"),
* to deal in the Software without restriction, including without limitation
* the rights to use, copy, modify, merge, publish, distribute, sublicense,
* and/or sell copies of the Software, and to permit persons to whom the
* Software is furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in
* all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/

#pragma once

#include <nvrhi/nvrhi.h>

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <d3d11.h>

namespace nvrhi::ObjectTypes
{
    constexpr ObjectType Nvrhi_D3D11_Device = 0x00010101;
};

namespace nvrhi::d3d11
{
    struct UavOverlapHooks
    {
        void* userData = nullptr;
        bool (*begin)(void* userData, ID3D11DeviceContext* deferredContext) = nullptr;
        void (*end)(void* userData, ID3D11DeviceContext* deferredContext) = nullptr;
    };

    struct DeviceDesc
    {
        IMessageCallback* messageCallback = nullptr;
        // Wrap an application-created immediate context from a device that supports
        // deferred contexts. Each NVRHI command list records on its own deferred context.
        ID3D11DeviceContext* context = nullptr;
        bool aftermathEnabled = false;
        // Optional hooks for the supplied device. Both functions must be provided and be
        // safe to call concurrently on different deferred contexts. A successful begin
        // must always be paired with an end that restores native UAV synchronization.
        // For AGS, the supplied device must have been created by AGS with deferred UAV
        // overlap support. Keep the corresponding AGS context and runtime alive as long
        // as the NVRHI device or any of its command lists exist.
        UavOverlapHooks uavOverlap;
    };

    // The D3D11_DeviceContext native object for a command list is its deferred
    // context. Requesting it keeps that command list on native UAV ordering.
    NVRHI_API DeviceHandle createDevice(const DeviceDesc& desc);

    NVRHI_API DXGI_FORMAT convertFormat(nvrhi::Format format);
}
