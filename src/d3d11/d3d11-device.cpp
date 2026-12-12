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

#include <nvrhi/common/misc.h>
#include <nvrhi/utils.h>
#include <sstream>
#include <iomanip>

namespace nvrhi::d3d11
{
    void Context::error(const std::string& message) const
    {
        if (messageCallback)
            messageCallback->message(MessageSeverity::Error, message.c_str());
    }

    void SetDebugName(ID3D11DeviceChild* pObject, const char* name)
    {
        D3D_SET_OBJECT_NAME_N_A(pObject, UINT(strlen(name)), name);
    }

    HRESULT GetSharedResourceHandle(ID3D11Resource* resource, bool ntHandle, HANDLE* sharedHandle)
    {
        if (ntHandle)
        {
            RefCountPtr<IDXGIResource1> dxgiResource;
            const HRESULT result = resource->QueryInterface(IID_PPV_ARGS(&dxgiResource));
            if (FAILED(result))
                return result;
            return dxgiResource->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE,
                nullptr, sharedHandle);
        }
        RefCountPtr<IDXGIResource> dxgiResource;
        const HRESULT result = resource->QueryInterface(IID_PPV_ARGS(&dxgiResource));
        if (FAILED(result))
            return result;
        return dxgiResource->GetSharedHandle(sharedHandle);
    }

    DeviceHandle createDevice(const DeviceDesc& desc)
    {
        RefCountPtr<ID3D11Device> nativeDevice;
        if (desc.context)
            desc.context->GetDevice(&nativeDevice);

        if (!nativeDevice || desc.context->GetType() != D3D11_DEVICE_CONTEXT_IMMEDIATE ||
            (nativeDevice->GetCreationFlags() & D3D11_CREATE_DEVICE_SINGLETHREADED) != 0)
        {
            if (desc.messageCallback)
                desc.messageCallback->message(MessageSeverity::Error, "D3D11 requires an immediate context from a device that supports deferred contexts.");
            return nullptr;
        }

        Device* device = new Device(desc);
        return DeviceHandle::Create(device);
    }

    Device::Device(const DeviceDesc& desc)
    {
        m_Context.messageCallback = desc.messageCallback;
        m_Context.immediateContext = desc.context;
        desc.context->GetDevice(&m_Context.device);
        m_Context.uavOverlap = desc.uavOverlap;

        D3D11_FEATURE_DATA_THREADING threading{};
        if (SUCCEEDED(m_Context.device->CheckFeatureSupport(D3D11_FEATURE_THREADING, &threading, sizeof(threading))))
            m_Context.nativeCommandLists = threading.DriverCommandLists != FALSE;

        D3D11_FEATURE_DATA_D3D11_OPTIONS options{};
        RefCountPtr<ID3D11DeviceContext1> immediateContext1;
        if (SUCCEEDED(desc.context->QueryInterface(IID_PPV_ARGS(&immediateContext1))) &&
            SUCCEEDED(m_Context.device->CheckFeatureSupport(D3D11_FEATURE_D3D11_OPTIONS, &options, sizeof(options))))
            m_Context.constantBufferRanges = options.ConstantBufferOffsetting != FALSE;

#if NVRHI_D3D11_WITH_NVAPI
        m_Context.nvapiAvailable = NvAPI_Initialize() == NVAPI_OK;

        if (m_Context.nvapiAvailable)
        {
            m_Context.nvapiDeferred = NvAPI_D3D_RegisterDevice(m_Context.device) == NVAPI_OK;

            NV_D3D11_FEATURE_DATA_RASTERIZER_SUPPORT rasterizerSupport{};
            if (NvAPI_D3D11_CheckFeatureSupport(m_Context.device, NV_D3D11_FEATURE_RASTERIZER,
                &rasterizerSupport, sizeof(rasterizerSupport)) == NVAPI_OK)
                m_ConservativeRasterizationSupported = rasterizerSupport.ConservativeRaster != FALSE;

            NV_QUERY_SINGLE_PASS_STEREO_SUPPORT_PARAMS stereoParams{};
            stereoParams.version = NV_QUERY_SINGLE_PASS_STEREO_SUPPORT_PARAMS_VER;

            if (m_Context.nvapiDeferred && NvAPI_D3D_QuerySinglePassStereoSupport(m_Context.device, &stereoParams) == NVAPI_OK && stereoParams.bSinglePassStereoSupported)
            {
                m_SinglePassStereoSupported = true;
            }

            // There is no query for HLSL extension UAV support, so query support for the oldest instruction available.
            bool supported = false;
            if (NvAPI_D3D11_IsNvShaderExtnOpCodeSupported(m_Context.device, NV_EXTN_OP_SHFL, &supported) == NVAPI_OK && supported)
            {
                m_HlslExtensionsSupported = true;
            }

            // There is no query for FastGS, so query support for FP16 atomics as a proxy.
            // Both features were introduced in the same architecture (Maxwell).
            supported = false;
            if (NvAPI_D3D11_IsNvShaderExtnOpCodeSupported(m_Context.device, NV_EXTN_OP_FP16_ATOMIC, &supported) == NVAPI_OK && supported)
            {
                m_FastGeometryShaderSupported = true;
            }
        }
#endif

#if NVRHI_WITH_AFTERMATH
        if (desc.aftermathEnabled)
        {
            auto CheckAftermathResult = [this](GFSDK_Aftermath_Result result)
            {
                if (!GFSDK_Aftermath_SUCCEED(result))
                {
                    std::stringstream ss;
                    ss << "Aftermath initialize call failed, result = 0x" << std::hex << std::setw(8) << result;
                    m_Context.error(ss.str());
                    return false;
                }
                return true;
            };
            const uint32_t aftermathFlags = GFSDK_Aftermath_FeatureFlags_EnableMarkers | GFSDK_Aftermath_FeatureFlags_EnableResourceTracking | GFSDK_Aftermath_FeatureFlags_GenerateShaderDebugInfo | GFSDK_Aftermath_FeatureFlags_EnableShaderErrorReporting;
            bool success = CheckAftermathResult(GFSDK_Aftermath_DX11_Initialize(GFSDK_Aftermath_Version_API, aftermathFlags, m_Context.device));
            if (success)
                m_AftermathEnabled = true;
        }
#endif

        D3D11_BUFFER_DESC bufferDesc = {};
        bufferDesc.ByteWidth = c_MaxPushConstantSize;
        bufferDesc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        bufferDesc.Usage = D3D11_USAGE_DEFAULT;
        bufferDesc.CPUAccessFlags = 0;
        const HRESULT res = m_Context.device->CreateBuffer(&bufferDesc, nullptr, &m_Context.pushConstantBuffer);

        if (FAILED(res))
        {
            std::stringstream ss;
            ss << "CreateBuffer call failed for the push constants buffer, HRESULT = 0x" << std::hex << std::setw(8) << res;
            m_Context.error(ss.str());
        }

    }

    Device::~Device() = default;

    GraphicsAPI Device::getGraphicsAPI()
    {
        return GraphicsAPI::D3D11;
    }

    Object Device::getNativeObject(ObjectType objectType)
    {
        switch (objectType)
        {
        case ObjectTypes::D3D11_Device:
            return Object(m_Context.device);
        case ObjectTypes::D3D11_DeviceContext:
            return Object(m_Context.immediateContext);
        case ObjectTypes::Nvrhi_D3D11_Device:
            return this;
        default:
            return nullptr;
        }
    }

    HeapHandle Device::createHeap(const HeapDesc&)
    {
        utils::NotSupported();
        return nullptr;
    }

    CommandListHandle Device::createCommandList(const CommandListParameters& params)
    {
        if (params.queueType != CommandQueue::Graphics)
        {
            m_Context.error("Non-graphics queues are not supported by the D3D11 backend.");
            return nullptr;
        }

        if (params.lifetimeTracker)
        {
            m_Context.error("External command list lifetime trackers are not supported by the D3D11 backend.");
            return nullptr;
        }

        RefCountPtr<ID3D11DeviceContext> recordingContext;
        const HRESULT result = m_Context.device->CreateDeferredContext(0, &recordingContext);
        if (FAILED(result))
        {
            std::stringstream message;
            message << "D3D11 CreateDeferredContext failed, HRESULT = 0x" << std::hex << result;
            m_Context.error(message.str());
            return nullptr;
        }
        return CommandListHandle::Create(new CommandList(m_Context, this, params, recordingContext));
    }

    uint64_t Device::executeCommandLists(ICommandList* const* commandLists, size_t count, CommandQueue queue)
    {
        if (queue != CommandQueue::Graphics)
        {
            m_Context.error("Non-graphics queues are not supported by the D3D11 backend.");
            return 0;
        }

        std::lock_guard lock(m_ImmediateContextMutex);
        for (size_t i = 0; i < count; ++i)
        {
            if (!commandLists[i] || commandLists[i]->getDevice() != this)
            {
                m_Context.error("D3D11 command list belongs to a different device.");
                return 0;
            }
            auto* commandList = checked_cast<CommandList*>(commandLists[i]);
            if (!commandList->m_RecordedCommands)
            {
                m_Context.error("D3D11 command list must be closed before submission.");
                return 0;
            }
        }

        for (size_t i = 0; i < count; ++i)
        {
            auto* commandList = checked_cast<CommandList*>(commandLists[i]);
            m_Context.immediateContext->ExecuteCommandList(commandList->m_RecordedCommands, TRUE);
        }

        return ++m_SubmissionID;
    }

    void Device::queueWaitForCommandList(CommandQueue waitQueue, CommandQueue executionQueue, uint64_t)
    {
        if (waitQueue != CommandQueue::Graphics || executionQueue != CommandQueue::Graphics)
            m_Context.error("Non-graphics queues are not supported by the D3D11 backend.");
    }

    Object Device::getNativeQueue(ObjectType objectType, CommandQueue queue)
    {
        if (queue == CommandQueue::Graphics && objectType == ObjectTypes::D3D11_DeviceContext)
            return Object(m_Context.immediateContext);
        return nullptr;
    }

    void Device::getTextureTiling(ITexture* texture, uint32_t* numTiles, PackedMipDesc* desc, TileShape* tileShape, uint32_t* subresourceTilingsNum, SubresourceTiling* subresourceTilings)
    {
        (void)texture;
        (void)numTiles;
        (void)desc;
        (void)tileShape;
        (void)subresourceTilingsNum;
        (void)subresourceTilings;

        utils::NotSupported();
    }

    void Device::updateTextureTileMappings(ITexture* texture, const TextureTilesMapping* tileMappings, uint32_t numTileMappings, CommandQueue executionQueue)
    {
        (void)texture;
        (void)tileMappings;
        (void)numTileMappings;
        (void)executionQueue;

        utils::NotSupported();
    }

    SamplerFeedbackTextureHandle Device::createSamplerFeedbackTexture(ITexture* pairedTexture, const SamplerFeedbackTextureDesc& desc)
    {
        (void)pairedTexture;
        (void)desc;

        utils::NotSupported();

        return nullptr;
    }

    SamplerFeedbackTextureHandle Device::createSamplerFeedbackForNativeTexture(ObjectType objectType, Object texture, ITexture* pairedTexture)
    {
        (void)objectType;
        (void)texture;
        (void)pairedTexture;

        utils::NotSupported();

        return nullptr;
    }

    bool Device::queryFeatureSupport(Feature feature, void* pInfo, size_t infoSize)
    {
        (void)pInfo;
        (void)infoSize;

        switch (feature)  // NOLINT(clang-diagnostic-switch-enum)
        {
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable: 4996)
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        case Feature::DeferredCommandLists:
            return true;
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
        case Feature::SinglePassStereo:
            return m_SinglePassStereoSupported;
        case Feature::FastGeometryShader:
            return m_FastGeometryShaderSupported;
        case Feature::ConservativeRasterization:
            return m_ConservativeRasterizationSupported;
        case Feature::ConstantBufferRanges:
            return m_Context.constantBufferRanges;
        case Feature::HlslExtensionUAV:
            return m_HlslExtensionsSupported;
        default:
            return false;
        }
    }

    FormatSupport Device::queryFormatSupport(Format format)
    {
        const DxgiFormatMapping& formatMapping = getDxgiFormatMapping(format);

        FormatSupport result = FormatSupport::None;

        UINT flags = 0;
        m_Context.device->CheckFormatSupport(formatMapping.rtvFormat, &flags);

        if (flags & D3D11_FORMAT_SUPPORT_BUFFER)
            result = result | FormatSupport::Buffer;
        if (flags & (D3D11_FORMAT_SUPPORT_TEXTURE1D | D3D11_FORMAT_SUPPORT_TEXTURE2D | D3D11_FORMAT_SUPPORT_TEXTURE3D | D3D11_FORMAT_SUPPORT_TEXTURECUBE))
            result = result | FormatSupport::Texture;
        if (flags & D3D11_FORMAT_SUPPORT_DEPTH_STENCIL)
            result = result | FormatSupport::DepthStencil;
        if (flags & D3D11_FORMAT_SUPPORT_RENDER_TARGET)
            result = result | FormatSupport::RenderTarget;
        if (flags & D3D11_FORMAT_SUPPORT_BLENDABLE)
            result = result | FormatSupport::Blendable;

        if (formatMapping.srvFormat != formatMapping.rtvFormat)
        {
            flags = 0;
            m_Context.device->CheckFormatSupport(formatMapping.srvFormat, &flags);
        }

        if (flags & D3D11_FORMAT_SUPPORT_IA_INDEX_BUFFER)
            result = result | FormatSupport::IndexBuffer;
        if (flags & D3D11_FORMAT_SUPPORT_IA_VERTEX_BUFFER)
            result = result | FormatSupport::VertexBuffer;
        if (flags & D3D11_FORMAT_SUPPORT_SHADER_LOAD)
            result = result | FormatSupport::ShaderLoad;
        if (flags & D3D11_FORMAT_SUPPORT_SHADER_SAMPLE)
            result = result | FormatSupport::ShaderSample;

        D3D11_FEATURE_DATA_FORMAT_SUPPORT2 featureData = {};
        featureData.InFormat = formatMapping.srvFormat;

        m_Context.device->CheckFeatureSupport(D3D11_FEATURE_FORMAT_SUPPORT2, &featureData, sizeof(featureData));

        if (featureData.OutFormatSupport2 & D3D11_FORMAT_SUPPORT2_UAV_ATOMIC_ADD)
            result = result | FormatSupport::ShaderAtomic;
        if (featureData.OutFormatSupport2 & D3D11_FORMAT_SUPPORT2_UAV_TYPED_LOAD)
            result = result | FormatSupport::ShaderUavLoad;
        if (featureData.OutFormatSupport2 & D3D11_FORMAT_SUPPORT2_UAV_TYPED_STORE)
            result = result | FormatSupport::ShaderUavStore;

        return result;
    }

    rt::PipelineHandle Device::createRayTracingPipeline(const rt::PipelineDesc&)
    {
        return nullptr;
    }

    rt::OpacityMicromapHandle Device::createOpacityMicromap(const rt::OpacityMicromapDesc& )
    {
        utils::NotSupported();
        return nullptr;
    }

    rt::AccelStructHandle Device::createAccelStruct(const rt::AccelStructDesc&)
    {
        return nullptr;
    }

    bool Device::queryTopLevelAccelStructPrebuildInfo(const rt::AccelStructDesc&,
        uint32_t, rt::AccelStructPrebuildInfo&)
    {
        return false;
    }

    MemoryRequirements Device::getAccelStructMemoryRequirements(rt::IAccelStruct*)
    {
        utils::NotSupported();
        return MemoryRequirements();
    }

    rt::cluster::OperationSizeInfo Device::getClusterOperationSizeInfo(const rt::cluster::OperationParams&)
    {
        utils::NotSupported();
        return rt::cluster::OperationSizeInfo();
    }

    bool Device::bindAccelStructMemory(rt::IAccelStruct*, IHeap*, uint64_t)
    {
        utils::NotSupported();
        return false;
    }

    MeshletPipelineHandle Device::createMeshletPipeline(const MeshletPipelineDesc&, FramebufferInfo const&)
    {
        utils::NotSupported();
        return nullptr;
    }

    MeshletPipelineHandle Device::createMeshletPipeline(const MeshletPipelineDesc&, IFramebuffer*)
    {
        utils::NotSupported();
        return nullptr;
    }

    bool Device::waitForIdle()
    {
        std::lock_guard lock(m_ImmediateContextMutex);
        if (!m_WaitForIdleQuery)
        {
            m_WaitForIdleQuery = createEventQuery();
        }

        if (!m_WaitForIdleQuery)
            return false;

        auto* query = checked_cast<EventQuery*>(m_WaitForIdleQuery.Get());
        m_Context.immediateContext->End(query->query);
        query->issued = true;
        query->resolved = false;
        return waitForEventQuery(query);
    }

    CommandListLifetimeTrackerHandle Device::createCommandListLifetimeTracker(CommandQueue executionQueue)
    {
        (void)executionQueue;
        m_Context.error("CommandListLifetimeTracker is not supported by the D3D11 backend.");
        return nullptr;
    }

    SamplerHandle Device::createSampler(const SamplerDesc& d)
    {
        D3D11_SAMPLER_DESC desc11;

        UINT reductionType = convertSamplerReductionType(d.reductionType);

        if (d.maxAnisotropy > 1.0f)
        {
            desc11.Filter = D3D11_ENCODE_ANISOTROPIC_FILTER(reductionType);
        }
        else
        {
            desc11.Filter = D3D11_ENCODE_BASIC_FILTER(
                d.minFilter ? D3D11_FILTER_TYPE_LINEAR : D3D11_FILTER_TYPE_POINT,
                d.magFilter ? D3D11_FILTER_TYPE_LINEAR : D3D11_FILTER_TYPE_POINT,
                d.mipFilter ? D3D11_FILTER_TYPE_LINEAR : D3D11_FILTER_TYPE_POINT,
                reductionType);
        }

        desc11.AddressU = convertSamplerAddressMode(d.addressU);
        desc11.AddressV = convertSamplerAddressMode(d.addressV);
        desc11.AddressW = convertSamplerAddressMode(d.addressW);

        desc11.MipLODBias = d.mipBias;
        desc11.MaxAnisotropy = std::max((UINT)d.maxAnisotropy, 1U);
        desc11.ComparisonFunc = D3D11_COMPARISON_LESS;
        desc11.BorderColor[0] = d.borderColor.r;
        desc11.BorderColor[1] = d.borderColor.g;
        desc11.BorderColor[2] = d.borderColor.b;
        desc11.BorderColor[3] = d.borderColor.a;
        desc11.MinLOD = 0;
        desc11.MaxLOD = D3D11_FLOAT32_MAX;

        RefCountPtr<ID3D11SamplerState> sState;
        const HRESULT res = m_Context.device->CreateSamplerState(&desc11, &sState);
        if (FAILED(res))
        {
            std::stringstream ss;
            ss << "CreateSamplerState call failed, HRESULT = 0x" << std::hex << std::setw(8) << res;
            m_Context.error(ss.str());
            return nullptr;
        }

        Sampler* sampler = new Sampler();
        sampler->sampler = sState;
        sampler->desc = d;
        return SamplerHandle::Create(sampler);
    }

    coopvec::DeviceFeatures Device::queryCoopVecFeatures()
    {
        utils::NotSupported();
        return coopvec::DeviceFeatures();
    }

    coopvec::MatMulFormatSupport Device::queryCoopVecMatMulFormatSupport(const coopvec::MatMulFormatCombo&)
    {
        utils::NotSupported();
        return coopvec::MatMulFormatSupport{};
    }

    coopvec::TrainingFormatSupport Device::queryCoopVecTrainingFormatSupport(coopvec::DataType)
    {
        utils::NotSupported();
        return coopvec::TrainingFormatSupport{};
    }

    size_t Device::getCoopVecMatrixSize(coopvec::DataType, coopvec::MatrixLayout, int, int)
    {
        utils::NotSupported();
        return 0;
    }

} // namespace nvrhi::d3d11
