#pragma once

#include <nvrhi/nvrhi.h>
#include <webgpu/webgpu.h>

namespace nvrhi::ObjectTypes
{
    constexpr ObjectType WebGPU_Device = 0x00040001;
    constexpr ObjectType WebGPU_Queue = 0x00040002;
    constexpr ObjectType WebGPU_Buffer = 0x00040003;
    constexpr ObjectType WebGPU_Texture = 0x00040004;
    constexpr ObjectType WebGPU_TextureView = 0x00040005;
    constexpr ObjectType WebGPU_Sampler = 0x00040006;
    constexpr ObjectType WebGPU_ShaderModule = 0x00040007;
    constexpr ObjectType WebGPU_ComputePipeline = 0x00040008;
    constexpr ObjectType WebGPU_RenderPipeline = 0x00040009;
}

namespace nvrhi::webgpu
{
    struct DeviceDesc
    {
        WGPUDevice device = nullptr;
        IMessageCallback* errorCB = nullptr;
    };

    // Retains the application-created device and its queue. Submit all NVRHI
    // work to CommandQueue::Graphics. Surface management belongs to the caller.
    // Keep the callback alive while using the wrapper or its resources.
    // Native callers sharing the device must coordinate device error scopes
    // and must unmap resources before submitting commands that use them.
    //
    // Shaders are WGSL. A binding number is its NVRHI slot plus the relevant
    // BindingLayoutDesc::bindingOffsets value. @group is the pipeline layout
    // index, or registerSpace when all layouts set registerSpaceIsDescriptorSet.
    // Declare the bound resources in the active entry points. Native automatic
    // pipeline layouts infer the format, dimension, and access of each binding.
    // Vertex shader locations follow the input attribute order, with array
    // elements occupying consecutive locations.
    NVRHI_API DeviceHandle createDevice(const DeviceDesc& desc);
}
