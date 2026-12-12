// Exercises optional queries and validation on real backends without windows.
#include <nvrhi/nvrhi.h>
#include <nvrhi/validation.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cinttypes>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
#if TEST_D3D11
#include <nvrhi/d3d11.h>
#include <d3d11sdklayers.h>
#include <d3dcompiler.h>
#endif
#if TEST_D3D12
#include <nvrhi/d3d12.h>
#include <d3d12sdklayers.h>
#endif
#if TEST_D3D11 || TEST_D3D12
#include <wrl/client.h>
#endif
#if TEST_WEBGPU
#include <nvrhi/webgpu.h>
#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>
#endif
#if TEST_VULKAN
#define VK_NO_PROTOTYPES
#include <nvrhi/vulkan.h>
#if !TEST_SHARED
#define VULKAN_HPP_DISPATCH_LOADER_DYNAMIC 1
#include <vulkan/vulkan.hpp>
VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE
#endif
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
static PFN_vkGetAccelerationStructureBuildSizesKHR g_vkGetAccelerationStructureBuildSizesKHR = nullptr;
#endif

static void check(bool value, const char* message)
{
    if (!value) throw std::runtime_error(message);
}

struct Messages : nvrhi::IMessageCallback
{
    unsigned errors = 0;
    void message(nvrhi::MessageSeverity severity, const char* text) override
    {
        if (severity == nvrhi::MessageSeverity::Error || severity == nvrhi::MessageSeverity::Fatal) ++errors;
        std::printf("NVRHI: %s\n", text);
    }
};

#if TEST_VULKAN
static void runVulkanSubmission(nvrhi::vulkan::IDevice* device, VkDevice native,
    PFN_vkGetDeviceProcAddr getDeviceProcAddr, bool bufferDeviceAddressEnabled)
{
    const auto createSemaphore = reinterpret_cast<PFN_vkCreateSemaphore>(getDeviceProcAddr(native, "vkCreateSemaphore"));
    const auto destroySemaphore = reinterpret_cast<PFN_vkDestroySemaphore>(getDeviceProcAddr(native, "vkDestroySemaphore"));
    const auto getSemaphoreCounterValue = reinterpret_cast<PFN_vkGetSemaphoreCounterValue>(getDeviceProcAddr(native, "vkGetSemaphoreCounterValue"));
    check(createSemaphore && destroySemaphore && getSemaphoreCounterValue, "Vulkan semaphore entry points");

    VkSemaphoreCreateInfo semaphoreInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkSemaphore binary;
    check(createSemaphore(native, &semaphoreInfo, nullptr, &binary) == VK_SUCCESS, "create binary semaphore");
    VkSemaphoreTypeCreateInfo timelineInfo{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    timelineInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    semaphoreInfo.pNext = &timelineInfo;
    VkSemaphore timeline;
    check(createSemaphore(native, &semaphoreInfo, nullptr, &timeline) == VK_SUCCESS, "create timeline semaphore");

    constexpr auto queue = nvrhi::CommandQueue::Graphics;
    constexpr uint32_t expected = 0x1234abcd;
    const auto sourceDesc = nvrhi::BufferDesc().setByteSize(sizeof(expected))
        .setInitialState(nvrhi::ResourceStates::Common).setKeepInitialState(true);
    auto source = device->createBuffer(sourceDesc);
    auto readbackDesc = sourceDesc;
    auto readback = device->createBuffer(readbackDesc.setCpuAccess(nvrhi::CpuAccessMode::Read));
    auto first = device->createCommandList();
    auto second = device->createCommandList();
    check(source && readback && first && second, "Vulkan submission resources");
    check((source->getGpuVirtualAddress() != 0) == bufferDeviceAddressEnabled, "Vulkan buffer address enablement");

    first->open();
    first->clearBufferUInt(source, expected);
    first->close();
    device->queueSignalSemaphore(queue, binary, 0);
    device->queueSignalSemaphore(queue, timeline, 1);
    const uint64_t firstID = device->executeCommandList(first);

    second->open();
    second->copyBuffer(readback, 0, source, 0, sizeof(expected));
    second->close();
    device->queueWaitForCommandList(queue, queue, firstID);
    device->queueWaitForSemaphore(queue, binary, 0);
    device->queueWaitForSemaphore(queue, timeline, 1);
    device->queueSignalSemaphore(queue, timeline, 2);
    const uint64_t secondID = device->executeCommandList(second);

    check(device->waitForIdle() && secondID > firstID &&
        device->queueGetCompletedInstance(queue) >= secondID, "Vulkan queue completion");
    uint64_t timelineValue = 0;
    check(getSemaphoreCounterValue(native, timeline, &timelineValue) == VK_SUCCESS && timelineValue == 2,
        "Vulkan external timeline semaphore completion");
    const auto* data = static_cast<const uint32_t*>(device->mapBuffer(readback, nvrhi::CpuAccessMode::Read));
    check(data && *data == expected, "Vulkan submission readback");
    device->unmapBuffer(readback);
    device->runGarbageCollection();
    destroySemaphore(native, timeline, nullptr);
    destroySemaphore(native, binary, nullptr);
}
#endif

#if TEST_D3D12
static void runD3D12BufferQueries(nvrhi::IDevice* device)
{
    ID3D12Device* native = device->getNativeObject(nvrhi::ObjectTypes::D3D12_Device);
    for (uint64_t size : {1024ull, 131072ull})
    {
        D3D12_HEAP_PROPERTIES heap = {};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC desc = {};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = size;
        desc.Height = 1;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        Microsoft::WRL::ComPtr<ID3D12Resource> resource;
        check(SUCCEEDED(native->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
            D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&resource))), "native buffer");
        auto buffer = device->createHandleForNativeBuffer(nvrhi::ObjectTypes::D3D12_Resource,
            resource.Get(), nvrhi::BufferDesc().setByteSize(size));
        check(buffer != nullptr, "import native buffer");
        const auto expected = native->GetResourceAllocationInfo(1, 1, &desc);
        check(expected.SizeInBytes >= size && expected.SizeInBytes != UINT64_MAX && expected.Alignment > 0,
            "valid native buffer requirements");
        nvrhi::MemoryRequirements requirements{123, 456};
        check(buffer->queryMemoryRequirements(requirements), "imported buffer query available");
        check(requirements.size == expected.SizeInBytes && requirements.alignment == expected.Alignment,
            "imported buffer requirements match native allocation");
        std::printf("Imported D3D12 buffer: bytes=%" PRIu64 " requirements=(%" PRIu64 ",%" PRIu64 ") native=(%" PRIu64 ",%" PRIu64 ")\n",
            size, requirements.size, requirements.alignment, expected.SizeInBytes, expected.Alignment);
    }

    auto buffer = device->createBuffer(nvrhi::BufferDesc().setByteSize(256)
        .setIsConstantBuffer(true).setIsVolatile(true).setMaxVersions(4));
    check(buffer != nullptr, "volatile constant buffer");
    nvrhi::MemoryRequirements requirements{123, 456};
    check(!buffer->queryMemoryRequirements(requirements), "volatile buffer query unavailable");
    check(requirements.size == 123 && requirements.alignment == 456, "volatile buffer preserves unavailable output");
    std::printf("Volatile D3D12 constant: unavailable, preserved=(%" PRIu64 ",%" PRIu64 ")\n",
        requirements.size, requirements.alignment);
}
#endif

static void runQueries(nvrhi::IDevice* device)
{
    const auto attribute = nvrhi::VertexAttributeDesc().setName("POSITION")
        .setFormat(nvrhi::Format::RG32_FLOAT).setElementStride(8);
    auto inputLayout = device->createInputLayout(&attribute, 1);
    check(inputLayout && inputLayout->getNumAttributes() == 1, "create input layout without a shader argument");
    const auto* storedAttribute = inputLayout->getAttributeDesc(0);
    check(storedAttribute && storedAttribute->name == attribute.name && storedAttribute->format == attribute.format,
        "input layout preserves its vertex attribute");

    nvrhi::MemoryRequirements requirements{123, 456};
    auto resource = nvrhi::ResourceHandle::Create(new nvrhi::RefCounter<nvrhi::IResource>());
    check(!resource->queryMemoryRequirements(requirements), "default resource query is unavailable");
    check(requirements.size == 123 && requirements.alignment == 456, "default query preserves output");
    check(!device->queryMemoryRequirements(requirements), "non-memory resource is unavailable");
    check(requirements.size == 123 && requirements.alignment == 456, "unsupported resource preserves output");
    std::printf("Default and non-memory resource: unavailable, preserved=(%" PRIu64 ",%" PRIu64 ")\n",
        requirements.size, requirements.alignment);
    const auto api = device->getGraphicsAPI();
    const bool memoryRequirementsSupported = api == nvrhi::GraphicsAPI::D3D12 || api == nvrhi::GraphicsAPI::VULKAN;
    for (uint64_t size : {1024ull, 131072ull})
    {
        auto buffer = device->createBuffer(nvrhi::BufferDesc().setByteSize(size));
        check(buffer != nullptr, "create buffer");
        nvrhi::IResource* base = buffer;
        if (!memoryRequirementsSupported)
        {
            check(!base->queryMemoryRequirements(requirements), "buffer requirements are unavailable");
            check(requirements.size == 123 && requirements.alignment == 456, "unavailable buffer query preserves output");
            continue;
        }

        check(base->queryMemoryRequirements(requirements), "buffer query via IResource dispatch");
        auto legacy = device->getBufferMemoryRequirements(buffer);
        check(requirements.size >= size && requirements.size == legacy.size &&
            requirements.alignment == legacy.alignment, "backing-buffer requirements");
        std::printf("Buffer: bytes=%" PRIu64 " requirements=(%" PRIu64 ",%" PRIu64 ") legacy=(%" PRIu64 ",%" PRIu64 ")\n",
            size, requirements.size, requirements.alignment, legacy.size, legacy.alignment);
    }

    if (memoryRequirementsSupported)
    {
        auto buffer = device->createBuffer(nvrhi::BufferDesc().setByteSize(131072).setIsVirtual(true));
        check(buffer && buffer->queryMemoryRequirements(requirements), "unbound virtual buffer query");
        const auto unbound = requirements;
        auto heap = device->createHeap(nvrhi::HeapDesc().setCapacity(requirements.size)
            .setType(nvrhi::HeapType::DeviceLocal));
        check(heap && device->bindBufferMemory(buffer, heap, 0), "bind virtual buffer");
        check(buffer->queryMemoryRequirements(requirements) && requirements.size == unbound.size &&
            requirements.alignment == unbound.alignment, "binding preserves virtual buffer requirements");
        std::printf("Virtual buffer: unbound and bound requirements match\n");
    }
    else
    {
        auto texture = device->createTexture(nvrhi::TextureDesc().setWidth(4).setHeight(4).setFormat(nvrhi::Format::RGBA8_UNORM));
        check(texture && !texture->queryMemoryRequirements(requirements), "texture requirements are unavailable");
        check(requirements.size == 123 && requirements.alignment == 456, "unavailable texture query preserves output");
        check(!device->queryFeatureSupport(nvrhi::Feature::VirtualResources), "backend reports no virtual resources");
    }

    if (device->getGraphicsAPI() == nvrhi::GraphicsAPI::VULKAN)
    {
        auto buffer = device->createBuffer(nvrhi::BufferDesc().setByteSize(256)
            .setIsConstantBuffer(true).setIsVolatile(true).setMaxVersions(4));
        check(buffer && buffer->queryMemoryRequirements(requirements), "Vulkan volatile buffer query");
        const auto legacy = device->getBufferMemoryRequirements(buffer);
        check(requirements.size >= 256 * 4 && requirements.size == legacy.size &&
            requirements.alignment == legacy.alignment, "Vulkan volatile multiversion backing storage");
        auto imported = device->createHandleForNativeBuffer(nvrhi::ObjectTypes::VK_Buffer,
            buffer->getNativeObject(nvrhi::ObjectTypes::VK_Buffer), buffer->getDesc());
        check(imported && imported->queryMemoryRequirements(requirements) && requirements.size == legacy.size &&
            requirements.alignment == legacy.alignment, "Vulkan imported backing requirements");
        std::printf("Vulkan volatile/imported buffer: multiversion requirements match\n");
    }

    if (device->queryFeatureSupport(nvrhi::Feature::TransientAttachments))
    {
        auto texture = device->createTexture(nvrhi::TextureDesc().setWidth(4).setHeight(4).setFormat(nvrhi::Format::RGBA8_UNORM)
            .setIsRenderTarget(true).setIsShaderResource(false).setIsTransientAttachment(true));
        check(texture && device->getTextureMemoryRequirements(texture).size > 0, "allocate Vulkan transient attachment");
        auto framebuffer = device->createFramebuffer(nvrhi::FramebufferDesc().addColorAttachment(
            nvrhi::FramebufferAttachment().setTexture(texture).setClearColor(nvrhi::Color(0, 0, 0, 1))
                .setStoreOp(nvrhi::AttachmentStoreOp::Discard)));
        check(framebuffer != nullptr, "bind transient attachment with clear and discard");
    }

#if TEST_D3D12
    if (device->getGraphicsAPI() == nvrhi::GraphicsAPI::D3D12)
        runD3D12BufferQueries(device);
#endif

    nvrhi::rt::AccelStructDesc desc;
    desc.isTopLevel = true;
    desc.topLevelMaxInstances = 8;
    desc.buildFlags = nvrhi::rt::AccelStructBuildFlags::AllowUpdate;
    nvrhi::rt::AccelStructPrebuildInfo info{123, 456, 789};
    const bool prebuildSupported = device->queryFeatureSupport(nvrhi::Feature::RayTracingAccelStruct);
    if (prebuildSupported)
    {
        check(device->queryTopLevelAccelStructPrebuildInfo(desc, 4, info), "prebuild capability");
        check(info.resultBytes > 0 && info.scratchBytes > 0, "prebuild bytes");
#if TEST_D3D12
        if (device->getGraphicsAPI() == nvrhi::GraphicsAPI::D3D12)
        {
            ID3D12Device* native = device->getNativeObject(nvrhi::ObjectTypes::D3D12_Device);
            Microsoft::WRL::ComPtr<ID3D12Device5> native5;
            check(SUCCEEDED(native->QueryInterface(IID_PPV_ARGS(&native5))), "native ray tracing device");
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs = {};
            inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
            inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
            inputs.NumDescs = 4;
            inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO expected = {};
            native5->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &expected);
            check(info.resultBytes == expected.ResultDataMaxSizeInBytes && info.scratchBytes == expected.ScratchDataSizeInBytes &&
                info.updateScratchBytes == expected.UpdateScratchDataSizeInBytes, "prebuild vs native D3D12");
            std::printf("TLAS count=4 capacity=8: result=%" PRIu64 " scratch=%" PRIu64 " update=%" PRIu64 " native=(%" PRIu64 ",%" PRIu64 ",%" PRIu64 ")\n",
                info.resultBytes, info.scratchBytes, info.updateScratchBytes,
                expected.ResultDataMaxSizeInBytes, expected.ScratchDataSizeInBytes, expected.UpdateScratchDataSizeInBytes);
        }
#endif
#if TEST_VULKAN
        if (device->getGraphicsAPI() == nvrhi::GraphicsAPI::VULKAN)
        {
            check(g_vkGetAccelerationStructureBuildSizesKHR != nullptr, "native Vulkan build sizes entry point");
            VkDevice native = device->getNativeObject(nvrhi::ObjectTypes::VK_Device);
            VkAccelerationStructureGeometryKHR geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
            geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
            geometry.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
            VkAccelerationStructureBuildGeometryInfoKHR buildInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
            buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
            buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
            buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            buildInfo.geometryCount = 1;
            buildInfo.pGeometries = &geometry;
            const uint32_t count = 4;
            VkAccelerationStructureBuildSizesInfoKHR expected{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
            g_vkGetAccelerationStructureBuildSizesKHR(native, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &buildInfo, &count, &expected);
            check(info.resultBytes == expected.accelerationStructureSize && info.scratchBytes == expected.buildScratchSize &&
                info.updateScratchBytes == expected.updateScratchSize, "prebuild vs native Vulkan");
            std::printf("TLAS count=4 capacity=8: result=%" PRIu64 " scratch=%" PRIu64 " update=%" PRIu64 " native=(%" PRIu64 ",%" PRIu64 ",%" PRIu64 ")\n",
                info.resultBytes, info.scratchBytes, info.updateScratchBytes,
                uint64_t(expected.accelerationStructureSize), uint64_t(expected.buildScratchSize), uint64_t(expected.updateScratchSize));
        }
#endif
        const auto original = info;
        desc.buildFlags = desc.buildFlags | nvrhi::rt::AccelStructBuildFlags::AllowEmptyInstances;
        check(device->queryTopLevelAccelStructPrebuildInfo(desc, 4, info) && info.resultBytes == original.resultBytes &&
            info.scratchBytes == original.scratchBytes, "NVRHI-only build flag masked");
        desc.buildFlags = nvrhi::rt::AccelStructBuildFlags::AllowUpdate;
        auto as = device->createAccelStruct(desc);
        check(as && as->queryMemoryRequirements(requirements), "AS query (including validation wrapper)");
        check(requirements.size >= info.resultBytes, "AS backing allocation");
        std::printf("TLAS backing requirements=(%" PRIu64 ",%" PRIu64 "); AllowEmptyInstances preserves prebuild sizes\n",
            requirements.size, requirements.alignment);
        info = {123, 456, 789};
        check(!device->queryTopLevelAccelStructPrebuildInfo(desc, 9, info), "instance count exceeds capacity");
        check(info.resultBytes == 123 && info.scratchBytes == 456 && info.updateScratchBytes == 789,
            "over-capacity prebuild preserves output");
        desc.isTopLevel = false;
        check(!device->queryTopLevelAccelStructPrebuildInfo(desc, 4, info), "BLAS is not TLAS");
        check(info.resultBytes == 123 && info.scratchBytes == 456 && info.updateScratchBytes == 789, "invalid prebuild preserves output");
        std::printf("TLAS count=9 capacity=8 and BLAS descriptor: unavailable, preserved=(%" PRIu64 ",%" PRIu64 ",%" PRIu64 ")\n",
            info.resultBytes, info.scratchBytes, info.updateScratchBytes);
    }
    else
    {
        std::printf("TLAS prebuild: unsupported on this backend, skipped\n");
    }
}

#if TEST_D3D11
struct D3D11OverlapProbe
{
    unsigned begins = 0;
    unsigned ends = 0;
    bool available = true;
};

static nvrhi::ShaderHandle compileD3D11Shader(nvrhi::IDevice* device, nvrhi::ShaderType type,
    const char* source, const char* target)
{
    Microsoft::WRL::ComPtr<ID3DBlob> bytecode;
    Microsoft::WRL::ComPtr<ID3DBlob> errors;
    if (FAILED(D3DCompile(source, std::strlen(source), nullptr, nullptr, nullptr, "main", target,
        0, 0, &bytecode, &errors)))
        throw std::runtime_error(errors ? static_cast<const char*>(errors->GetBufferPointer()) : "compile DXBC shader");

    auto shader = device->createShader(nvrhi::ShaderDesc().setShaderType(type),
        bytecode->GetBufferPointer(), bytecode->GetBufferSize());
    check(shader != nullptr, "create DXBC shader");
    return shader;
}

static void runD3D11Work(nvrhi::IDevice* device, D3D11OverlapProbe* overlap)
{
    auto bufferDesc = nvrhi::BufferDesc().setByteSize(16).setCanHaveRawViews(true).setCanHaveUAVs(true);
    auto first = device->createBuffer(bufferDesc);
    auto second = device->createBuffer(bufferDesc);
    auto readback = device->createBuffer(nvrhi::BufferDesc().setByteSize(16).setCpuAccess(nvrhi::CpuAccessMode::Read));
    auto uploadList = device->createCommandList();
    auto computeList = device->createCommandList();
    auto event = device->createEventQuery();
    auto timer = device->createTimerQuery();
    check(first && second && readback && uploadList && computeList && event && timer, "create D3D11 work resources");
    check(uploadList != computeList, "separate D3D11 recording contexts");

    auto compute = compileD3D11Shader(device, nvrhi::ShaderType::Compute,
        "RWByteAddressBuffer dst : register(u0);"
        "[numthreads(1,1,1)] void main() { dst.Store(0, dst.Load(0) + 1); }", "cs_5_0");
    auto copy = compileD3D11Shader(device, nvrhi::ShaderType::Compute,
        "ByteAddressBuffer src : register(t0); RWByteAddressBuffer dst : register(u0);"
        "[numthreads(1,1,1)] void main() { dst.Store(4, src.Load(0) + 1); }", "cs_5_0");
    const auto writeItem = nvrhi::BindingLayoutItem::RawBuffer_UAV(0);
    auto writerLayout = device->createBindingLayout(nvrhi::BindingLayoutDesc().setVisibility(nvrhi::ShaderType::Compute).addItem(writeItem));
    auto copyLayout = device->createBindingLayout(nvrhi::BindingLayoutDesc().setVisibility(nvrhi::ShaderType::Compute)
        .addItem(writeItem).addItem(nvrhi::BindingLayoutItem::RawBuffer_SRV(0)));
    check(writerLayout && copyLayout, "create D3D11 UAV and SRV layouts");
    auto firstWriter = device->createBindingSet(nvrhi::BindingSetDesc().addItem(nvrhi::BindingSetItem::RawBuffer_UAV(0, first)), writerLayout);
    auto secondWriter = device->createBindingSet(nvrhi::BindingSetDesc().addItem(nvrhi::BindingSetItem::RawBuffer_UAV(0, second)), writerLayout);
    auto copySet = device->createBindingSet(nvrhi::BindingSetDesc().addItem(nvrhi::BindingSetItem::RawBuffer_UAV(0, first))
        .addItem(nvrhi::BindingSetItem::RawBuffer_SRV(0, second)), copyLayout);
    auto writerPipeline = device->createComputePipeline(nvrhi::ComputePipelineDesc().setComputeShader(compute).addBindingLayout(writerLayout));
    auto copyPipeline = device->createComputePipeline(nvrhi::ComputePipelineDesc().setComputeShader(copy).addBindingLayout(copyLayout));
    check(firstWriter && secondWriter && copySet && writerPipeline && copyPipeline, "create D3D11 compute pipelines and bindings");

    auto vertexShader = compileD3D11Shader(device, nvrhi::ShaderType::Vertex,
        "float4 main(float2 p : POSITION) : SV_Position { return float4(p, 0, 1); }", "vs_5_0");
    const auto attribute = nvrhi::VertexAttributeDesc().setName("POSITION").setFormat(nvrhi::Format::RG32_FLOAT).setElementStride(8);
    auto layout = device->createInputLayout(&attribute, 1);
    auto graphics = device->createGraphicsPipeline(nvrhi::GraphicsPipelineDesc().setInputLayout(layout).setVertexShader(vertexShader),
        nvrhi::FramebufferInfo());
    check(graphics != nullptr, "create native D3D11 input layout at pipeline creation");

    uploadList->open();
    computeList->open();
    const uint32_t firstData[] = {7, 0, 0, 0};
    const uint32_t secondData[] = {23, 0, 0, 0};
    const uint32_t offsetData = 41;
    uploadList->writeBuffer(first, firstData, sizeof(firstData));
    uploadList->writeBuffer(second, secondData, sizeof(secondData));
    uploadList->writeBuffer(first, &offsetData, sizeof(offsetData), 8);
    uploadList->close();

    computeList->beginTimerQuery(timer);
    computeList->setComputeState(nvrhi::ComputeState().setPipeline(writerPipeline).addBindingSet(firstWriter));
    computeList->dispatch(1);
    computeList->setComputeState(nvrhi::ComputeState().setPipeline(writerPipeline).addBindingSet(secondWriter));
    computeList->dispatch(1);
    if (overlap)
        check(overlap->begins == 1 && overlap->ends == 0, "attempt overlap for independent D3D11 UAV work");
    computeList->dispatch(1);
    if (overlap)
        check(overlap->ends == unsigned(overlap->available), "WAW dependency ends active D3D11 UAV overlap");
    computeList->setComputeState(nvrhi::ComputeState().setPipeline(copyPipeline).addBindingSet(copySet));
    computeList->dispatch(1);
    computeList->setEnableUavBarriersForBuffer(first, false);
    computeList->setComputeState(nvrhi::ComputeState().setPipeline(writerPipeline).addBindingSet(firstWriter));
    computeList->dispatch(1);
    computeList->dispatch(0);
    if (overlap && overlap->available)
        check(overlap->begins == 2 && overlap->ends == 1, "allow explicitly unordered D3D11 UAV work");
    computeList->commitBarriers();
    if (overlap)
        check(overlap->begins == (overlap->available ? 2u : 1u) &&
            overlap->ends == (overlap->available ? 2u : 0u), "close only successful overlap scopes");
    computeList->endTimerQuery(timer);
    computeList->copyBuffer(readback, 0, first, 0, sizeof(firstData));
    computeList->close();

    check(!device->pollEventQuery(event), "unissued D3D11 event is incomplete");
    nvrhi::ICommandList* pending[] = {uploadList, computeList};
    check(device->executeCommandLists(pending, std::size(pending)) != 0, "submit D3D11 lists in caller order");
    device->setEventQuery(event, nvrhi::CommandQueue::Graphics);
    device->waitEventQuery(event);
    check(device->pollEventQuery(event) && device->pollTimerQuery(timer), "D3D11 event and timer complete");
    check(device->getTimerQueryTime(timer) >= 0.f, "D3D11 timer returns elapsed seconds");
    const auto* data = static_cast<const uint32_t*>(device->mapBuffer(readback, nvrhi::CpuAccessMode::Read));
    check(data != nullptr, "map D3D11 readback");
    const bool dataMatches = data[0] == 9 && data[1] == 26 && data[2] == offsetData && data[3] == 0;
    device->unmapBuffer(readback);
    check(dataMatches, "D3D11 deferred uploads and dependent UAV/SRV readback");
    std::printf("D3D11 deferred lists: offset upload, UAV/SRV ordering, readback and native queries verified\n");
}
#endif

#if TEST_VALIDATION
static void runValidationChecks(nvrhi::IDevice* device, Messages& messages)
{
    const unsigned initialErrors = messages.errors;
    auto expectError = [&messages](auto operation, const char* description)
    {
        const unsigned before = messages.errors;
        operation();
        check(messages.errors == before + 1, description);
        messages.errors = before;
    };

    {
        auto first = device->createCommandList();
        auto second = device->createCommandList();
        check(first && second, "create independent command lists");
        expectError([&] { first->close(); }, "close-before-open remains invalid");
        first->open();
        second->open();
        check(messages.errors == initialErrors, "multiple command lists can be open independently");
        expectError([&] { first->open(); }, "double-open remains invalid");
        expectError([&] { device->executeCommandList(first); }, "submitting an open list remains invalid");
        first->close();
        second->close();
        first->open();
        first->close();
        check(messages.errors == initialErrors, "closed command list can be rerecorded before submission");
        device->executeCommandList(first);
        device->executeCommandList(second);
        device->waitForIdle();
    }

    auto layoutDesc = nvrhi::BindingLayoutDesc().setVisibility(nvrhi::ShaderType::Compute)
        .setRegisterSpaceAndDescriptorSet(1).addItem(nvrhi::BindingLayoutItem::RawBuffer_SRV(0));
    auto layout = device->createBindingLayout(layoutDesc);
    auto buffer = device->createBuffer(nvrhi::BufferDesc().setByteSize(256).setCanHaveRawViews(true));
    check(layout && buffer, "create nonzero register-space resources");
    auto bindingSet = device->createBindingSet(
        nvrhi::BindingSetDesc().addItem(nvrhi::BindingSetItem::RawBuffer_SRV(0, buffer)), layout);
    check(bindingSet != nullptr, "binding set matches its nonzero register-space layout");

    layoutDesc.addItem(nvrhi::BindingLayoutItem::RawBuffer_SRV(0));
    expectError([&] { check(!device->createBindingLayout(layoutDesc), "reject duplicate bindings"); },
        "exact duplicate binding validation remains active");

    auto volatileLayout = nvrhi::BindingLayoutDesc().setVisibility(nvrhi::ShaderType::Compute);
    for (uint32_t slot = 0; slot <= nvrhi::c_MaxVolatileConstantBuffersPerLayout; ++slot)
        volatileLayout.addItem(nvrhi::BindingLayoutItem::VolatileConstantBuffer(slot));
    expectError([&] { check(!device->createBindingLayout(volatileLayout), "reject too many volatile buffers"); },
        "volatile constant buffer limit remains active");
    check(messages.errors == initialErrors, "no unexpected validation errors");
    std::printf("Validation: independent command lists, register spaces and invalid usage verified\n");
}
#endif

static void runDevice(nvrhi::IDevice* device, Messages& messages)
{
    check(device != nullptr, "NVRHI device");
    std::printf("Device path: raw\n");
    runQueries(device);
#if TEST_VALIDATION
    auto validation = nvrhi::validation::createValidationLayer(device);
    std::printf("Device path: validation\n");
    runQueries(validation);
    runValidationChecks(validation, messages);
#endif
    device->waitForIdle();
    device->runGarbageCollection();
    check(messages.errors == 0, "no validation/backend errors");
}

#if TEST_WEBGPU
static nvrhi::ShaderHandle createWgslShader(nvrhi::IDevice* device, nvrhi::ShaderType type, const char* source)
{
    auto shader = device->createShader(nvrhi::ShaderDesc().setShaderType(type), source, std::strlen(source));
    check(shader != nullptr, "create WGSL shader");
    return shader;
}

static void runWebGpuWork(nvrhi::IDevice* device, bool attachmentOps = false)
{
    const uint32_t input = 37;
    auto buffer = device->createBuffer(nvrhi::BufferDesc().setByteSize(sizeof(input))
        .setCanHaveRawViews(true).setCanHaveUAVs(true));
    auto readback = device->createBuffer(nvrhi::BufferDesc().setByteSize(sizeof(input)).setCpuAccess(nvrhi::CpuAccessMode::Read));
    auto layout = device->createBindingLayout(nvrhi::BindingLayoutDesc().setVisibility(nvrhi::ShaderType::Compute)
        .addItem(nvrhi::BindingLayoutItem::RawBuffer_UAV(0)));
    check(buffer && readback && layout, "create WebGPU compute resources");

    auto computeShader = createWgslShader(device, nvrhi::ShaderType::Compute, R"(
        @group(0) @binding(384) var<storage, read_write> data: array<u32>;
        @compute @workgroup_size(1) fn main() {
            data[0] += 5u;
        }
    )");
    auto compute = device->createComputePipeline(nvrhi::ComputePipelineDesc()
        .setComputeShader(computeShader).addBindingLayout(layout));
    auto set = device->createBindingSet(nvrhi::BindingSetDesc().addItem(nvrhi::BindingSetItem::RawBuffer_UAV(0, buffer)), layout);
    check(compute && set, "create WebGPU compute pipeline and binding set");

    auto colorDesc = nvrhi::TextureDesc().setWidth(4).setHeight(4).setFormat(nvrhi::Format::RGBA8_UNORM).setIsRenderTarget(true);
    auto color = device->createTexture(colorDesc);
    auto staging = device->createStagingTexture(colorDesc, nvrhi::CpuAccessMode::Read);
    check(color && staging, "create WebGPU render target and staging texture");
    auto attachment = nvrhi::FramebufferAttachment().setTexture(color);
    if (attachmentOps)
    {
        check(device->queryFeatureSupport(nvrhi::Feature::FramebufferLoadStoreOps), "WebGPU attachment load/store capability");
        attachment.setClearColor(nvrhi::Color(0.f, 1.f, 0.f, 1.f));
    }
    auto framebuffer = device->createFramebuffer(nvrhi::FramebufferDesc().addColorAttachment(attachment));
    check(framebuffer != nullptr, "create WebGPU framebuffer");
    auto vertex = createWgslShader(device, nvrhi::ShaderType::Vertex, R"(
        @vertex fn main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
            let positions = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
            return vec4f(positions[index], 0, 1);
        }
    )");
    auto pixel = createWgslShader(device, nvrhi::ShaderType::Pixel, R"(
        @fragment fn main() -> @location(0) vec4f {
            return vec4f(1, 0, 0, 1);
        }
    )");
    const auto renderState = nvrhi::RenderState()
        .setRasterState(nvrhi::RasterState().setCullMode(nvrhi::RasterCullMode::None).setScissorEnable(true))
        .setDepthStencilState(nvrhi::DepthStencilState().setDepthTestEnable(false).setDepthWriteEnable(false));
    auto graphics = device->createGraphicsPipeline(nvrhi::GraphicsPipelineDesc()
        .setVertexShader(vertex).setPixelShader(pixel).setRenderState(renderState), framebuffer->getFramebufferInfo());
    auto commands = device->createCommandList();
    auto event = device->createEventQuery();
    check(graphics && commands && event, "create WebGPU draw and submission objects");

    const bool indirectCount = device->queryFeatureSupport(nvrhi::Feature::DrawIndirectCount);
    nvrhi::BufferHandle drawArguments;
    nvrhi::BufferHandle drawCount;
    if (indirectCount)
    {
        drawArguments = device->createBuffer(nvrhi::BufferDesc().setByteSize(sizeof(nvrhi::DrawIndirectArguments)).setIsDrawIndirectArgs(true));
        drawCount = device->createBuffer(nvrhi::BufferDesc().setByteSize(sizeof(uint32_t)).setIsDrawIndirectArgs(true));
        check(drawArguments && drawCount, "create WebGPU GPU-counted draw buffers");
    }

    commands->open();
    commands->writeBuffer(buffer, &input, sizeof(input));
    commands->setComputeState(nvrhi::ComputeState().setPipeline(compute).addBindingSet(set));
    commands->dispatch(1);
    commands->copyBuffer(readback, 0, buffer, 0, sizeof(input));
    const uint32_t green = 0xff00ff00;
    uint32_t initialPixels[16];
    std::fill(std::begin(initialPixels), std::end(initialPixels), attachmentOps ? 0xffff0000 : green);
    commands->writeTexture(color, 0, 0, initialPixels, 16);
    if (indirectCount)
    {
        const auto args = nvrhi::DrawIndirectArguments().setVertexCount(3).setInstanceCount(1);
        const uint32_t count = 1;
        commands->writeBuffer(drawArguments, &args, sizeof(args));
        commands->writeBuffer(drawCount, &count, sizeof(count));
    }
    auto graphicsState = nvrhi::GraphicsState().setPipeline(graphics).setFramebuffer(framebuffer)
        .setIndirectParams(drawArguments).setIndirectCountBuffer(drawCount);
    const auto draw = [&](nvrhi::Rect scissor) {
        graphicsState.setViewport(nvrhi::ViewportState().addViewport(nvrhi::Viewport(4.f, 4.f)).addScissorRect(scissor));
        commands->setGraphicsState(graphicsState);
        if (indirectCount)
            commands->drawIndirectCount(0, 0, 1);
        else
            commands->draw(nvrhi::DrawArguments().setVertexCount(3));
    };
    draw(nvrhi::Rect(2, 2));
    const nvrhi::TextureSlice slice;
    if (attachmentOps)
    {
        commands->copyTexture(staging, slice, color, slice);
        draw(nvrhi::Rect(2, 4, 0, 2));
    }
    commands->copyTexture(staging, slice, color, slice);
    commands->close();
    check(device->executeCommandList(commands) != 0, "submit WebGPU command list");
    device->setEventQuery(event, nvrhi::CommandQueue::Graphics);
    device->waitEventQuery(event);
    check(device->pollEventQuery(event), "WebGPU event query signals");
    const auto* data = static_cast<const uint32_t*>(device->mapBuffer(readback, nvrhi::CpuAccessMode::Read));
    check(data && *data == 42, "WebGPU compute buffer readback");
    device->unmapBuffer(readback);
    size_t rowPitch = 0;
    const auto* pixels = static_cast<const uint8_t*>(device->mapStagingTexture(staging, slice, nvrhi::CpuAccessMode::Read, &rowPitch));
    const uint8_t red[] = {255, 0, 0, 255};
    check(pixels && rowPitch >= 16 && std::memcmp(pixels + rowPitch + 4, red, sizeof(red)) == 0 &&
        std::memcmp(pixels + 3 * rowPitch + 12, &green, sizeof(green)) == 0,
        "WebGPU graphics texture readback");
    if (attachmentOps)
        check(std::memcmp(pixels + rowPitch + 12, red, sizeof(red)) == 0,
            "WebGPU preserves the framebuffer across a split without repeating its clear");
    device->unmapStagingTexture(staging);
    device->runGarbageCollection();

    if (attachmentOps)
    {
        check(device->queryFeatureSupport(nvrhi::Feature::FramebufferColorResolve), "WebGPU in-pass color resolve feature");
        auto multisample = device->createTexture(nvrhi::TextureDesc(colorDesc)
            .setDimension(nvrhi::TextureDimension::Texture2DMS).setSampleCount(4));
        check(multisample != nullptr, "create WebGPU multisample attachment");
        auto resolveFramebuffer = device->createFramebuffer(nvrhi::FramebufferDesc().addColorAttachment(
            nvrhi::FramebufferAttachment().setTexture(multisample).setClearColor(nvrhi::Color(0, 1, 0, 1))
                .setStoreOp(nvrhi::AttachmentStoreOp::Discard).setResolveTexture(color)));
        check(resolveFramebuffer != nullptr, "create WebGPU resolve framebuffer");
        auto resolvePipeline = device->createGraphicsPipeline(nvrhi::GraphicsPipelineDesc()
            .setVertexShader(vertex).setPixelShader(pixel).setRenderState(renderState), resolveFramebuffer->getFramebufferInfo());
        check(resolvePipeline != nullptr, "create WebGPU multisample pipeline");
        commands->open();
        commands->setGraphicsState(nvrhi::GraphicsState().setPipeline(resolvePipeline).setFramebuffer(resolveFramebuffer));
        commands->copyTexture(staging, slice, color, slice);
        commands->close();
        check(device->executeCommandList(commands) != 0 && device->waitForIdle(), "submit WebGPU in-pass resolve");
        pixels = static_cast<const uint8_t*>(device->mapStagingTexture(staging, slice, nvrhi::CpuAccessMode::Read, &rowPitch));
        check(pixels && std::memcmp(pixels, &green, sizeof(green)) == 0, "WebGPU resolves clear before discarding MSAA source");
        device->unmapStagingTexture(staging);
        device->runGarbageCollection();
    }
    if (indirectCount)
        std::puts("WebGPU GPU-counted non-indexed draw verified");
}

static void runWebGpuBackend(Messages& messages)
{
    WGPUInstance instance = wgpuCreateInstance(nullptr);
    check(instance != nullptr, "WebGPU instance");
    WGPUAdapter adapter = nullptr;
    WGPURequestAdapterCallbackInfo adapterCallback = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
    adapterCallback.mode = WGPUCallbackMode_AllowSpontaneous;
    adapterCallback.userdata1 = &adapter;
    adapterCallback.callback = [](WGPURequestAdapterStatus status, WGPUAdapter result, WGPUStringView, void* context, void*) {
        if (status == WGPURequestAdapterStatus_Success)
            *static_cast<WGPUAdapter*>(context) = result;
    };
    wgpuInstanceRequestAdapter(instance, nullptr, adapterCallback);
    check(adapter != nullptr, "WebGPU adapter");

    WGPUDevice native = nullptr;
    WGPURequestDeviceCallbackInfo deviceCallback = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
    deviceCallback.mode = WGPUCallbackMode_AllowSpontaneous;
    deviceCallback.userdata1 = &native;
    deviceCallback.callback = [](WGPURequestDeviceStatus status, WGPUDevice result, WGPUStringView, void* context, void*) {
        if (status == WGPURequestDeviceStatus_Success)
            *static_cast<WGPUDevice*>(context) = result;
    };
    WGPUDeviceDescriptor deviceDesc = WGPU_DEVICE_DESCRIPTOR_INIT;
    const WGPUFeatureName drawCountFeature = WGPUFeatureName(WGPUNativeFeature_MultiDrawIndirectCount);
    if (wgpuAdapterHasFeature(adapter, drawCountFeature))
    {
        deviceDesc.requiredFeatureCount = 1;
        deviceDesc.requiredFeatures = &drawCountFeature;
    }
    deviceDesc.uncapturedErrorCallbackInfo.userdata1 = &messages;
    deviceDesc.uncapturedErrorCallbackInfo.callback = [](const WGPUDevice*, WGPUErrorType, WGPUStringView message, void* context, void*) {
        const auto text = message.data
            ? std::string(message.data, message.length == WGPU_STRLEN ? std::strlen(message.data) : message.length)
            : std::string("WebGPU native error");
        static_cast<Messages*>(context)->message(nvrhi::MessageSeverity::Error, text.c_str());
    };
    wgpuAdapterRequestDevice(adapter, &deviceDesc, deviceCallback);
    check(native != nullptr, "WebGPU native device");
    {
        nvrhi::webgpu::DeviceDesc desc;
        desc.device = native;
        desc.errorCB = &messages;
        auto device = nvrhi::webgpu::createDevice(desc);
        runDevice(device, messages);
        runWebGpuWork(device);
#if TEST_VALIDATION
        runWebGpuWork(nvrhi::validation::createValidationLayer(device), true);
#endif
    }
    wgpuDeviceRelease(native);
    wgpuAdapterRelease(adapter);
    wgpuInstanceRelease(instance);
    check(messages.errors == 0, "no WebGPU native or wrapper errors");
    std::printf("WebGPU: WGSL compute, draw, staging readback and event verified\n");
}
#endif

int main(int argc, char** argv)
{
    try
    {
        check(argc == 2, "specify d3d11, d3d12, vulkan or webgpu");
        const std::string backend = argv[1];
        Messages messages;
#if TEST_D3D11
        if (backend == "d3d11")
        {
            Microsoft::WRL::ComPtr<ID3D11Device> native;
            Microsoft::WRL::ComPtr<ID3D11DeviceContext> context;
            HRESULT result = E_FAIL;
            for (auto driver : {D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP})
            {
                for (UINT flags : {UINT(D3D11_CREATE_DEVICE_DEBUG), 0u})
                {
                    result = D3D11CreateDevice(nullptr, driver, nullptr, flags, nullptr, 0,
                        D3D11_SDK_VERSION, &native, nullptr, &context);
                    if (SUCCEEDED(result))
                    {
                        std::printf("D3D11 device: %s, native debug layer %s\n",
                            driver == D3D_DRIVER_TYPE_HARDWARE ? "hardware" : "WARP", flags ? "enabled" : "unavailable");
                        break;
                    }
                }
                if (SUCCEEDED(result))
                    break;
            }
            check(SUCCEEDED(result), "D3D11 hardware or WARP device");

            nvrhi::d3d11::DeviceDesc desc;
            desc.context = context.Get();
            desc.messageCallback = &messages;
            auto device = nvrhi::d3d11::createDevice(desc);
            runDevice(device, messages);
            runD3D11Work(device, nullptr);

            for (bool available : {true, false})
            {
                D3D11OverlapProbe overlap;
                overlap.available = available;
                desc.uavOverlap.userData = &overlap;
                desc.uavOverlap.begin = [](void* userData, ID3D11DeviceContext* deferredContext)
                {
                    check(deferredContext->GetType() == D3D11_DEVICE_CONTEXT_DEFERRED, "D3D11 overlap uses deferred context");
                    auto& probe = *static_cast<D3D11OverlapProbe*>(userData);
                    ++probe.begins;
                    return probe.available;
                };
                desc.uavOverlap.end = [](void* userData, ID3D11DeviceContext*)
                {
                    ++static_cast<D3D11OverlapProbe*>(userData)->ends;
                };
                auto hookDevice = nvrhi::d3d11::createDevice(desc);
                check(hookDevice != nullptr, "create D3D11 device with overlap hooks");
                runD3D11Work(hookDevice, &overlap);
            }
            check(messages.errors == 0, "no D3D11 backend errors");

            Microsoft::WRL::ComPtr<ID3D11InfoQueue> infoQueue;
            if (SUCCEEDED(native.As(&infoQueue)))
            {
                for (UINT64 i = 0; i < infoQueue->GetNumStoredMessages(); ++i)
                {
                    SIZE_T size = 0;
                    check(SUCCEEDED(infoQueue->GetMessage(i, nullptr, &size)), "D3D11 message size");
                    std::vector<uint8_t> storage(size);
                    auto message = reinterpret_cast<D3D11_MESSAGE*>(storage.data());
                    check(SUCCEEDED(infoQueue->GetMessage(i, message, &size)), "D3D11 message");
                    if (message->Severity == D3D11_MESSAGE_SEVERITY_ERROR ||
                        message->Severity == D3D11_MESSAGE_SEVERITY_CORRUPTION)
                        throw std::runtime_error(message->pDescription);
                }
            }
        }
        else
#endif
#if TEST_D3D12
        if (backend == "d3d12")
        {
            Microsoft::WRL::ComPtr<ID3D12Debug> debug;
            if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug))))
                debug->EnableDebugLayer();
            std::printf("D3D12 native debug layer: %s\n", debug ? "enabled" : "unavailable");
            Microsoft::WRL::ComPtr<ID3D12Device> native;
            check(SUCCEEDED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&native))), "D3D12 device");
            Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
            D3D12_COMMAND_QUEUE_DESC queueDesc = {};
            check(SUCCEEDED(native->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&queue))), "D3D12 queue");
            nvrhi::d3d12::DeviceDesc desc;
            desc.pDevice = native.Get();
            desc.pGraphicsCommandQueue = queue.Get();
            desc.errorCB = &messages;
            for (bool enhancedBarriers : {false, true})
            {
                desc.enableEnhancedBarriers = enhancedBarriers;
                std::printf("D3D12 requested enhanced barriers: %s\n", enhancedBarriers ? "on" : "off");
                auto device = nvrhi::d3d12::createDevice(desc);
                check(device && device->queryFeatureSupport(nvrhi::Feature::DrawIndirectCount), "D3D12 indirect draw count feature");
                runDevice(device, messages);
            }
            Microsoft::WRL::ComPtr<ID3D12InfoQueue> infoQueue;
            if (SUCCEEDED(native.As(&infoQueue)))
            {
                for (UINT64 i = 0; i < infoQueue->GetNumStoredMessages(); ++i)
                {
                    SIZE_T size = 0;
                    check(SUCCEEDED(infoQueue->GetMessage(i, nullptr, &size)), "D3D12 message size");
                    std::vector<uint8_t> storage(size);
                    auto message = reinterpret_cast<D3D12_MESSAGE*>(storage.data());
                    check(SUCCEEDED(infoQueue->GetMessage(i, message, &size)), "D3D12 message");
                    if (message->Severity == D3D12_MESSAGE_SEVERITY_ERROR ||
                        message->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION)
                        throw std::runtime_error(message->pDescription);
                }
            }
        }
        else
#endif
#if TEST_VULKAN
        if (backend == "vulkan")
        {
#ifdef _WIN32
            auto loader = LoadLibraryA("vulkan-1.dll");
            check(loader != nullptr, "Vulkan loader");
#define LOAD_VK(name) auto name = reinterpret_cast<PFN_##name>(GetProcAddress(loader, #name)); check(name != nullptr, #name)
#else
            auto loader = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
            check(loader != nullptr, "Vulkan loader");
#define LOAD_VK(name) auto name = reinterpret_cast<PFN_##name>(dlsym(loader, #name)); check(name != nullptr, #name)
#endif
            LOAD_VK(vkGetInstanceProcAddr);
            LOAD_VK(vkCreateInstance);
            LOAD_VK(vkEnumeratePhysicalDevices);
            LOAD_VK(vkGetPhysicalDeviceProperties);
            LOAD_VK(vkGetPhysicalDeviceFeatures2);
            LOAD_VK(vkGetPhysicalDeviceQueueFamilyProperties);
            LOAD_VK(vkCreateDevice);
            LOAD_VK(vkGetDeviceQueue);
            LOAD_VK(vkGetDeviceProcAddr);
            LOAD_VK(vkEnumerateDeviceExtensionProperties);
            LOAD_VK(vkDestroyDevice);
            LOAD_VK(vkDestroyInstance);
#undef LOAD_VK
            VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
            app.apiVersion = VK_API_VERSION_1_4;
            VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
            instanceInfo.pApplicationInfo = &app;
            VkInstance instance;
            check(vkCreateInstance(&instanceInfo, nullptr, &instance) == VK_SUCCESS, "Vulkan instance");
            uint32_t count = 0;
            check(vkEnumeratePhysicalDevices(instance, &count, nullptr) == VK_SUCCESS && count, "Vulkan physical devices");
            std::vector<VkPhysicalDevice> physical(count);
            check(vkEnumeratePhysicalDevices(instance, &count, physical.data()) == VK_SUCCESS, "Vulkan enumeration");
            VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
            uint32_t family = 0;
            for (VkPhysicalDevice candidate : physical)
            {
                VkPhysicalDeviceProperties properties;
                vkGetPhysicalDeviceProperties(candidate, &properties);
                if (properties.apiVersion < app.apiVersion)
                    continue;

                vkGetPhysicalDeviceQueueFamilyProperties(candidate, &count, nullptr);
                std::vector<VkQueueFamilyProperties> families(count);
                vkGetPhysicalDeviceQueueFamilyProperties(candidate, &count, families.data());
                for (family = 0; family < count; ++family)
                {
                    if (families[family].queueFlags & VK_QUEUE_GRAPHICS_BIT)
                        break;
                }
                if (family < count)
                {
                    physicalDevice = candidate;
                    break;
                }
            }
            check(physicalDevice != VK_NULL_HANDLE, "Vulkan 1.4 physical device with a graphics queue");

            uint32_t extensionCount = 0;
            check(vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extensionCount, nullptr) == VK_SUCCESS, "Vulkan extension count");
            std::vector<VkExtensionProperties> available(extensionCount);
            check(vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extensionCount, available.data()) == VK_SUCCESS, "Vulkan extensions");
            const char* rayTracingExtensions[] = {
                VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
                VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME};
            std::vector<const char*> enabledExtensions;
            for (const char* name : rayTracingExtensions)
                for (const auto& extension : available)
                    if (std::strcmp(extension.extensionName, name) == 0) { enabledExtensions.push_back(name); break; }
            VkPhysicalDeviceAccelerationStructureFeaturesKHR supportedAccel{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
            VkPhysicalDeviceVulkan14Features supported14{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES};
            VkPhysicalDeviceVulkan13Features supported13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
            VkPhysicalDeviceVulkan12Features supported12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
            VkPhysicalDeviceFeatures2 supported{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            supported.pNext = &supported12;
            supported12.pNext = &supported13;
            supported13.pNext = &supported14;
            if (enabledExtensions.size() == std::size(rayTracingExtensions))
                supported14.pNext = &supportedAccel;
            vkGetPhysicalDeviceFeatures2(physicalDevice, &supported);
            check(supported12.timelineSemaphore && supported13.synchronization2 && supported13.dynamicRendering,
                "Vulkan baseline features");

            const bool rayTracing = supportedAccel.accelerationStructure && supported12.bufferDeviceAddress;
            if (!rayTracing)
                enabledExtensions.clear();
            const auto extensionsWithoutCalibration = enabledExtensions.size();
            for (const char* name : { VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME, VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME })
            {
                if (std::any_of(available.begin(), available.end(), [&](const VkExtensionProperties& extension) {
                    return std::strcmp(extension.extensionName, name) == 0;
                }))
                {
                    enabledExtensions.push_back(name);
                    break;
                }
            }
            std::printf("Vulkan ray tracing: %s\n", rayTracing ? "enabled" : "unavailable");
            float priority = 1.f;
            VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
            queueInfo.queueFamilyIndex = family;
            queueInfo.queueCount = 1;
            queueInfo.pQueuePriorities = &priority;
            VkPhysicalDeviceAccelerationStructureFeaturesKHR accelFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
            accelFeatures.accelerationStructure = rayTracing;
            VkPhysicalDeviceVulkan14Features features14{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES};
            features14.pNext = rayTracing ? &accelFeatures : nullptr;
            features14.maintenance5 = supported14.maintenance5;
            VkPhysicalDeviceVulkan13Features features13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
            features13.pNext = &features14;
            features13.dynamicRendering = VK_TRUE;
            features13.synchronization2 = VK_TRUE;
            features13.maintenance4 = supported13.maintenance4;
            VkPhysicalDeviceVulkan12Features features12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
            features12.pNext = &features13;
            features12.timelineSemaphore = VK_TRUE;
            features12.bufferDeviceAddress = supported12.bufferDeviceAddress;
            features12.drawIndirectCount = supported12.drawIndirectCount;
            VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
            deviceInfo.pNext = &features12;
            deviceInfo.queueCreateInfoCount = 1;
            deviceInfo.pQueueCreateInfos = &queueInfo;
            deviceInfo.enabledExtensionCount = uint32_t(enabledExtensions.size());
            deviceInfo.ppEnabledExtensionNames = enabledExtensions.data();
            VkDevice native;
            check(vkCreateDevice(physicalDevice, &deviceInfo, nullptr, &native) == VK_SUCCESS, "Vulkan 1.4 device");
            if (rayTracing)
                g_vkGetAccelerationStructureBuildSizesKHR = reinterpret_cast<PFN_vkGetAccelerationStructureBuildSizesKHR>(
                    vkGetDeviceProcAddr(native, "vkGetAccelerationStructureBuildSizesKHR"));
            nvrhi::vulkan::DeviceDesc desc{};
            desc.instance = instance;
            desc.deviceExtensions = enabledExtensions.data();
            desc.numDeviceExtensions = enabledExtensions.size();
            desc.physicalDevice = physicalDevice;
            desc.device = native;
            desc.apiVersion = app.apiVersion;
            desc.bufferDeviceAddressSupported = features12.bufferDeviceAddress != VK_FALSE;
            desc.synchronization2Enabled = features13.synchronization2 != VK_FALSE;
            desc.maintenance4Enabled = features13.maintenance4 != VK_FALSE;
            desc.maintenance5Enabled = features14.maintenance5 != VK_FALSE;
            desc.drawIndirectCountSupported = features12.drawIndirectCount != VK_FALSE;
            desc.graphicsQueueIndex = int(family);
            vkGetDeviceQueue(native, family, 0, &desc.graphicsQueue);
            desc.errorCB = &messages;
#if !TEST_SHARED
            VULKAN_HPP_DEFAULT_DISPATCHER.init(instance, vkGetInstanceProcAddr, native);
#endif
            std::vector<uint8_t> pipelineCacheData;
            {
                auto device = nvrhi::vulkan::createDevice(desc);
                check(device && device->queryFeatureSupport(nvrhi::Feature::DrawIndirectCount) == desc.drawIndirectCountSupported,
                    "Vulkan indirect draw count follows enabled core feature");
                runDevice(device, messages);
                runVulkanSubmission(device, native, vkGetDeviceProcAddr, desc.bufferDeviceAddressSupported);
                check(device->getPipelineCacheData(pipelineCacheData) &&
                    pipelineCacheData.size() >= sizeof(VkPipelineCacheHeaderVersionOne), "export Vulkan pipeline cache");
                nvrhi::vulkan::CalibratedTimestamps calibration;
                if (device->getCalibratedTimestamps(calibration))
                {
                    check(enabledExtensions.size() > extensionsWithoutCalibration && calibration.deviceTickPeriodNanoseconds > 0.0,
                        "Vulkan calibrated timestamp units");
                    check(calibration.hostTimeDomain != VK_TIME_DOMAIN_DEVICE_KHR, "Vulkan host timestamp domain");
                    std::printf("Vulkan timestamp calibration: GPU=%" PRIu64 " host=%" PRIu64 " deviation=%" PRIu64 " ns\n",
                        calibration.deviceTicks, calibration.hostTicks, calibration.maxDeviationNanoseconds);
                }
                else
                {
                    std::printf("Vulkan timestamp calibration: no supported host/device clock pair\n");
                }
                std::printf("Vulkan synchronization2 submission: binary and timeline semaphores, GPU readback verified\n");
            }
            {
                desc.bufferDeviceAddressSupported = false;
                desc.synchronization2Enabled = false;
                desc.maintenance4Enabled = false;
                desc.drawIndirectCountSupported = false;
                desc.numDeviceExtensions = extensionsWithoutCalibration;
                desc.pipelineCacheData = pipelineCacheData.data();
                desc.pipelineCacheDataSize = pipelineCacheData.size();
                auto device = nvrhi::vulkan::createDevice(desc);
                check(device != nullptr, "Vulkan device with fallback paths");
                runVulkanSubmission(device, native, vkGetDeviceProcAddr, desc.bufferDeviceAddressSupported);
                std::vector<uint8_t> reexported;
                check(device->getPipelineCacheData(reexported) && reexported.size() >= sizeof(VkPipelineCacheHeaderVersionOne),
                    "export Vulkan pipeline cache after importing its bytes");
                nvrhi::vulkan::CalibratedTimestamps calibration;
                calibration.hostTicks = 123;
                check(!device->getCalibratedTimestamps(calibration) && calibration.hostTicks == 123,
                    "undeclared Vulkan timestamp calibration preserves output");
                std::printf("Vulkan legacy submission: binary and timeline semaphores, GPU readback verified\n");
            }
            check(messages.errors == 0, "no unexpected Vulkan errors");
            vkDestroyDevice(native, nullptr);
            vkDestroyInstance(instance, nullptr);
#ifdef _WIN32
            FreeLibrary(loader);
#else
            dlclose(loader);
#endif
        }
        else
#endif
#if TEST_WEBGPU
        if (backend == "webgpu")
            runWebGpuBackend(messages);
        else
#endif
            throw std::runtime_error("backend not compiled");
        std::printf("PASS: %s optional memory queries, native/validation paths\n", backend.c_str());
        return 0;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
