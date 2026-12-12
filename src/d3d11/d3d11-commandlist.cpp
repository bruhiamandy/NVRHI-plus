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

#include "d3d11-backend.h"
#include <algorithm>
#include <nvrhi/utils.h>

namespace nvrhi::d3d11
{
    CommandList::CommandList(const Context& context, IDevice* device, const CommandListParameters& params,
        ID3D11DeviceContext* recordingContext)
        : m_Context(context)
        , m_Device(device)
        , m_Desc(params)
        , m_RecordingContext(recordingContext)
    {
        m_RecordingContext->QueryInterface(IID_PPV_ARGS(&m_RecordingContext1));
        m_RecordingContext->QueryInterface(IID_PPV_ARGS(&m_UserDefinedAnnotation));
        m_UavOverlapAvailable = m_Context.nvapiDeferred || (m_Context.uavOverlap.begin && m_Context.uavOverlap.end);
#if NVRHI_WITH_AFTERMATH
        if (m_Device->isAftermathEnabled() && GFSDK_Aftermath_SUCCEED(
            GFSDK_Aftermath_DX11_CreateContextHandle(m_RecordingContext, &m_AftermathContext)))
            m_Device->getAftermathCrashDumpHelper().registerAftermathMarkerTracker(&m_AftermathTracker);
#endif
    }

    CommandList::~CommandList()
    {
#if NVRHI_WITH_AFTERMATH
        if (m_AftermathContext)
        {
            m_Device->getAftermathCrashDumpHelper().unRegisterAftermathMarkerTracker(&m_AftermathTracker);
            GFSDK_Aftermath_ReleaseContextHandle(m_AftermathContext);
        }
#endif
        if (m_IsOpen)
            commitBarriers();
    }

    Object CommandList::getNativeObject(ObjectType objectType)
    {
        switch (objectType)
        {
        case ObjectTypes::D3D11_DeviceContext:
            // External commands on the deferred context don't participate in dependency tracking.
            commitBarriers();
            m_UavOverlapAvailable = false;
            return Object(m_RecordingContext);
        default:
            return nullptr;
        }
    }

    void CommandList::open()
    {
        if (m_IsOpen)
        {
            m_Context.error("D3D11 command list is already open.");
            return;
        }
        m_RecordedCommands = nullptr;
        m_IsOpen = true;
        m_DisabledUavBarriers.clear();
        m_RecentUavReads.clear();
        m_RecentUavWrites.clear();
        clearState();
    }

    void CommandList::close()
    {
        if (!m_IsOpen)
        {
            m_Context.error("D3D11 command list is already closed.");
            return;
        }

        clearState();
        m_IsOpen = false;
        const HRESULT result = m_RecordingContext->FinishCommandList(FALSE, &m_RecordedCommands);
        if (FAILED(result))
            m_Context.error("D3D11 FinishCommandList failed.");
    }

    void CommandList::clearState()
    {
        commitBarriers();
        resetState();
    }

    void CommandList::resetState()
    {
        m_RecordingContext->ClearState();

#if NVRHI_D3D11_WITH_NVAPI
        if (m_CurrentGraphicsStateValid && m_CurrentSinglePassStereoState.enabled)
        {
            NvAPI_D3D_SetSinglePassStereoMode(m_RecordingContext, 1, 0, 0);
            m_CurrentSinglePassStereoState = {};
        }
#endif

        m_CurrentGraphicsStateValid = false;
        m_CurrentComputeStateValid = false;

        // Release the strong references to pipeline objects
        m_CurrentGraphicsPipeline = nullptr;
        m_CurrentFramebuffer = nullptr;
        m_CurrentBindings.resize(0);
        m_CurrentVertexBuffers.resize(0);
        m_CurrentIndexBuffer = nullptr;
        m_CurrentComputePipeline = nullptr;
        m_CurrentIndirectBuffer = nullptr;
        m_CurrentBlendConstantColor = Color{};
    }

    void CommandList::setEnableUavBarriersForTexture(ITexture* texture, bool enableBarriers)
    {
        setEnableUavBarriers(texture, enableBarriers);
    }

    void CommandList::setEnableUavBarriersForBuffer(IBuffer* buffer, bool enableBarriers)
    {
        setEnableUavBarriers(buffer, enableBarriers);
    }

    void CommandList::setEnableUavBarriers(IResource* resource, bool enable)
    {
        auto* native = static_cast<ID3D11Resource*>(resource->getNativeObject(ObjectTypes::D3D11_Resource));
        if (enable)
            m_DisabledUavBarriers.erase(native);
        else
            m_DisabledUavBarriers.insert(native);
        commitBarriers();
    }

    void CommandList::setEnableAutomaticBarriers(bool enable)
    {
        m_EnableAutomaticBarriers = enable;
        commitBarriers();
    }

    void CommandList::commitBarriers()
    {
        if (m_UavOverlapActive)
        {
            if (m_Context.uavOverlap.begin && m_Context.uavOverlap.end)
                m_Context.uavOverlap.end(m_Context.uavOverlap.userData, m_RecordingContext);
#if NVRHI_D3D11_WITH_NVAPI
            else if (NvAPI_D3D11_EndUAVOverlap(m_RecordingContext) != NVAPI_OK)
            {
                m_Context.error("NvAPI_D3D11_EndUAVOverlap failed.");
                m_UavOverlapAvailable = false;
            }
#endif
            m_UavOverlapActive = false;
        }
        m_UavScopeReady = false;
    }

    void CommandList::prepareForResourceAccess(ID3D11Resource* resource)
    {
        commitBarriers();
        if (m_UavOverlapAvailable)
            m_RecentUavReads.insert(resource);
    }

    void CommandList::prepareForDrawOrDispatch(ShaderType stages)
    {
        if (!m_EnableAutomaticBarriers || !m_UavOverlapAvailable)
            return;

        std::unordered_set<ID3D11Resource*> reads;
        std::unordered_set<ID3D11Resource*> writes;
        auto addResource = [](auto& resources, IResource* resource)
        {
            if (resource)
            {
                auto* native = static_cast<ID3D11Resource*>(resource->getNativeObject(ObjectTypes::D3D11_Resource));
                if (native)
                    resources.insert(native);
            }
        };

        for (const auto& bindingSet : m_CurrentBindings)
        {
            if (!bindingSet || (bindingSet->getLayout()->getDesc()->visibility & stages) == 0)
                continue;

            for (const auto& binding : bindingSet->getDesc()->bindings)
            {
                switch (binding.type)
                {
                case ResourceType::Texture_UAV:
                case ResourceType::TypedBuffer_UAV:
                case ResourceType::StructuredBuffer_UAV:
                case ResourceType::RawBuffer_UAV:
                    addResource(writes, binding.resourceHandle);
                    break;
                default:
                    addResource(reads, binding.resourceHandle);
                    break;
                }
            }
        }

        addResource(reads, m_CurrentIndirectBuffer);
        addResource(reads, m_CurrentIndexBuffer);
        for (const auto& buffer : m_CurrentVertexBuffers)
            addResource(reads, buffer);

        // The driver still orders non-UAV accesses against one another. Track attachments
        // here to close the overlap scope when an attachment aliases a previous or next UAV.
        if (m_CurrentFramebuffer)
        {
            for (const auto& attachment : m_CurrentFramebuffer->getDesc().colorAttachments)
                addResource(reads, attachment.texture);
            addResource(reads, m_CurrentFramebuffer->getDesc().depthAttachment.texture);
        }

        if (writes.empty())
        {
            commitBarriers();
            m_RecentUavReads.insert(reads.begin(), reads.end());
            return;
        }

        const bool dependency = std::any_of(reads.begin(), reads.end(), [this](auto* resource)
            { return m_RecentUavWrites.count(resource) != 0; }) ||
            std::any_of(writes.begin(), writes.end(), [this](auto* resource)
            {
                return m_RecentUavReads.count(resource) != 0 ||
                    (m_RecentUavWrites.count(resource) != 0 && m_DisabledUavBarriers.count(resource) == 0);
            });

        if (dependency)
        {
            // The first dependent operation executes with native synchronization enabled.
            commitBarriers();
        }
        else if (!m_UavOverlapActive && m_UavScopeReady)
        {
            if (m_Context.uavOverlap.begin && m_Context.uavOverlap.end)
                m_UavOverlapActive = m_Context.uavOverlap.begin(m_Context.uavOverlap.userData, m_RecordingContext);
#if NVRHI_D3D11_WITH_NVAPI
            else if (m_Context.nvapiDeferred)
                m_UavOverlapActive = NvAPI_D3D11_BeginUAVOverlap(m_RecordingContext) == NVAPI_OK;
#endif
            m_UavOverlapAvailable = m_UavOverlapActive;
        }

        m_RecentUavReads.insert(reads.begin(), reads.end());
        m_RecentUavWrites.insert(writes.begin(), writes.end());
        // An earlier independent UAV access can still be outstanding after a boundary.
        // Keep access history across scopes and always start a new scope with ordered work.
        m_UavScopeReady = true;
    }

    void CommandList::beginMarker(const char* name)
    {
        if (m_UserDefinedAnnotation)
        {
            wchar_t bufW[1024];
            MultiByteToWideChar(CP_ACP, MB_PRECOMPOSED, name, -1, bufW, ARRAYSIZE(bufW));

            m_UserDefinedAnnotation->BeginEvent(bufW);
        }
#if NVRHI_WITH_AFTERMATH
        if (m_AftermathContext)
        {
            const size_t aftermathMarker = m_AftermathTracker.pushEvent(name);
            GFSDK_Aftermath_SetEventMarker(m_AftermathContext, (const void*)aftermathMarker, 0);
        }
#endif
    }

    void CommandList::endMarker()
    {
        if (m_UserDefinedAnnotation)
        {
            m_UserDefinedAnnotation->EndEvent();
        }
#if NVRHI_WITH_AFTERMATH
        if (m_AftermathContext)
            m_AftermathTracker.popEvent();
#endif
    }

    void CommandList::setPushConstants(const void* data, size_t byteSize)
    {
        if (byteSize > c_MaxPushConstantSize)
            return;

        commitBarriers();
        char paddedData[c_MaxPushConstantSize] = {};
        memcpy(paddedData, data, byteSize);

        m_RecordingContext->UpdateSubresource(
            m_Context.pushConstantBuffer, 0, nullptr,
            paddedData, 0, 0);
    }

    void CommandList::setMeshletState(const MeshletState&)
    {
        utils::NotSupported();
    }

    void CommandList::dispatchMesh(uint32_t, uint32_t, uint32_t)
    {
        utils::NotSupported();
    }

    void CommandList::dispatchMeshIndirect(uint32_t, uint32_t)
    {
        utils::NotSupported();
    }

    void CommandList::dispatchMeshIndirectCount(uint32_t, uint32_t, uint32_t)
    {
        utils::NotSupported();
    }

    void CommandList::setRayTracingState(const rt::State&)
    {
        utils::NotSupported();
    }

    void CommandList::dispatchRays(const rt::DispatchRaysArguments&)
    {
        utils::NotSupported();
    }

    void CommandList::buildOpacityMicromap(rt::IOpacityMicromap* , const rt::OpacityMicromapDesc& )
    {
        utils::NotSupported();
    }

    void CommandList::buildBottomLevelAccelStruct(rt::IAccelStruct*, const rt::GeometryDesc*, size_t, rt::AccelStructBuildFlags)
    {
        utils::NotSupported();
    }

    void CommandList::compactBottomLevelAccelStructs()
    {
        utils::NotSupported();
    }

    void CommandList::copyRaytracingAccelerationStructure(rt::IAccelStruct*, rt::IAccelStruct*)
    {
        utils::NotSupported();
    }

    void CommandList::buildTopLevelAccelStruct(rt::IAccelStruct*, const rt::InstanceDesc*, size_t, rt::AccelStructBuildFlags)
    {
        utils::NotSupported();
    }

    void CommandList::buildTopLevelAccelStructFromBuffer(rt::IAccelStruct*, nvrhi::IBuffer*, uint64_t, size_t, rt::AccelStructBuildFlags)
    {
        utils::NotSupported();
    }

    void CommandList::executeMultiIndirectClusterOperation(const rt::cluster::OperationDesc&)
    {
        utils::NotSupported();
    }

    void CommandList::convertCoopVecMatrices(coopvec::ConvertMatrixLayoutDesc const*, size_t)
    {
        utils::NotSupported();
    }

} // namespace nvrhi::d3d11
