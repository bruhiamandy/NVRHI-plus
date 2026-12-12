#include "webgpu-backend.h"

#include <limits>

namespace nvrhi::webgpu
{
    namespace
    {
        std::string readString(WGPUStringView value)
        {
            if (!value.data)
                return {};
            if (value.length == WGPU_STRLEN)
                return value.data;
            return std::string(value.data, value.length);
        }

        uint32_t layerCount(const TextureDesc& desc)
        {
            return textureDimension(desc.dimension) == WGPUTextureDimension_3D ? 1 : desc.arraySize;
        }

        uint32_t nativeTextureDepth(const TextureDesc& desc)
        {
            return textureDimension(desc.dimension) == WGPUTextureDimension_3D ? desc.depth : desc.arraySize;
        }

        bool validTextureShape(const TextureDesc& desc)
        {
            if (desc.isTransientAttachment || desc.width == 0 || desc.height == 0 || desc.depth == 0 || desc.arraySize == 0 ||
                desc.mipLevels == 0 || desc.mipLevels > 32 || desc.sampleQuality != 0)
                return false;
            switch (desc.dimension)
            {
            case TextureDimension::Texture1D:
                return desc.height == 1 && desc.depth == 1 && desc.arraySize == 1 &&
                    desc.mipLevels == 1 && desc.sampleCount == 1;
            case TextureDimension::Texture2D:
                return desc.depth == 1 && desc.arraySize == 1 && desc.sampleCount == 1;
            case TextureDimension::Texture2DArray:
                return desc.depth == 1 && desc.sampleCount == 1;
            case TextureDimension::TextureCube:
                return desc.depth == 1 && desc.arraySize == 6 && desc.width == desc.height && desc.sampleCount == 1;
            case TextureDimension::TextureCubeArray:
                return desc.depth == 1 && desc.arraySize % 6 == 0 && desc.width == desc.height && desc.sampleCount == 1;
            case TextureDimension::Texture2DMS:
                return desc.depth == 1 && desc.arraySize == 1 && desc.mipLevels == 1 && desc.sampleCount == 4;
            case TextureDimension::Texture3D:
                return desc.arraySize == 1 && desc.sampleCount == 1;
            default:
                return false;
            }
        }

        WGPUTextureFormat compatibleViewFormat(Format format)
        {
            switch (format)
            {
            case Format::RGBA8_UNORM: return WGPUTextureFormat_RGBA8UnormSrgb;
            case Format::SRGBA8_UNORM: return WGPUTextureFormat_RGBA8Unorm;
            case Format::BGRA8_UNORM: return WGPUTextureFormat_BGRA8UnormSrgb;
            case Format::SBGRA8_UNORM: return WGPUTextureFormat_BGRA8Unorm;
            case Format::BC1_UNORM: return WGPUTextureFormat_BC1RGBAUnormSrgb;
            case Format::BC1_UNORM_SRGB: return WGPUTextureFormat_BC1RGBAUnorm;
            case Format::BC2_UNORM: return WGPUTextureFormat_BC2RGBAUnormSrgb;
            case Format::BC2_UNORM_SRGB: return WGPUTextureFormat_BC2RGBAUnorm;
            case Format::BC3_UNORM: return WGPUTextureFormat_BC3RGBAUnormSrgb;
            case Format::BC3_UNORM_SRGB: return WGPUTextureFormat_BC3RGBAUnorm;
            case Format::BC7_UNORM: return WGPUTextureFormat_BC7RGBAUnormSrgb;
            case Format::BC7_UNORM_SRGB: return WGPUTextureFormat_BC7RGBAUnorm;
            default: return WGPUTextureFormat_Undefined;
            }
        }

        WGPUBufferUsage bufferUsage(const Context& context, const BufferDesc& desc)
        {
            WGPUBufferUsage binding = WGPUBufferUsage_None;
            if (desc.isConstantBuffer)
                binding |= WGPUBufferUsage_Uniform;
            if (desc.canHaveRawViews || desc.structStride != 0 || desc.canHaveUAVs)
                binding |= WGPUBufferUsage_Storage;
            if (desc.isVertexBuffer)
                binding |= WGPUBufferUsage_Vertex;
            if (desc.isIndexBuffer)
                binding |= WGPUBufferUsage_Index;
            if (desc.isDrawIndirectArgs)
                binding |= WGPUBufferUsage_Indirect;

            if (desc.cpuAccess == CpuAccessMode::None)
                return binding | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc;

            if (binding != WGPUBufferUsage_None)
            {
                if (!context.hasFeature(WGPUFeatureName(WGPUNativeFeature_MappablePrimaryBuffers)))
                    return WGPUBufferUsage_None;

                return binding | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc |
                    (desc.cpuAccess == CpuAccessMode::Read ? WGPUBufferUsage_MapRead : WGPUBufferUsage_MapWrite);
            }

            return desc.cpuAccess == CpuAccessMode::Read
                ? WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst
                : WGPUBufferUsage_MapWrite | WGPUBufferUsage_CopySrc;
        }

        bool validBufferDesc(const BufferDesc& desc)
        {
            return desc.byteSize != 0 && !desc.canHaveTypedViews && !desc.isVirtual && !desc.isVolatile &&
                !desc.isAccelStructBuildInput && !desc.isAccelStructStorage && !desc.isShaderBindingTable &&
                desc.sharedResourceFlags == SharedResourceFlags::None;
        }

        WGPUTextureUsage textureBindingUsage(const TextureDesc& desc)
        {
            WGPUTextureUsage usage = WGPUTextureUsage_None;
            if (desc.isShaderResource)
                usage |= WGPUTextureUsage_TextureBinding;
            if (desc.isRenderTarget)
                usage |= WGPUTextureUsage_RenderAttachment;
            if (desc.isUAV)
                usage |= WGPUTextureUsage_StorageBinding;
            return usage;
        }
    }

    Context::Context(const DeviceDesc& desc)
        : errorCB(desc.errorCB)
    {
        wgpuDeviceAddRef(desc.device);
        device.reset(desc.device);
        queue.reset(wgpuDeviceGetQueue(device.get()));
        wgpuDeviceGetLimits(device.get(), &limits);
    }

    void Context::error(std::string_view message) const
    {
        if (errorCB)
            errorCB->message(MessageSeverity::Error, std::string(message).c_str());
    }

    bool Context::popScope(std::string& message)
    {
        struct Result
        {
            bool valid = false;
            std::atomic<bool> done = false;
            std::string* message;
        } result;
        result.message = &message;

        WGPUPopErrorScopeCallbackInfo callback = WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
        callback.mode = WGPUCallbackMode_AllowSpontaneous;
        callback.userdata1 = &result;
        callback.callback = [](WGPUPopErrorScopeStatus status, WGPUErrorType errorType, WGPUStringView details,
            void* userdata, void*) {
            auto& target = *static_cast<Result*>(userdata);
            target.valid = status == WGPUPopErrorScopeStatus_Success && errorType == WGPUErrorType_NoError;
            if (!target.valid && target.message->empty())
                *target.message = readString(details);
            target.done.store(true, std::memory_order_release);
        };

        // wgpu-native v29 pops validation scopes synchronously.
        wgpuDevicePopErrorScope(device.get(), callback);
        while (!result.done.load(std::memory_order_acquire))
            wgpuDevicePoll(device.get(), true, nullptr);
        return result.valid;
    }

    NativeBuffer Context::createBuffer(const WGPUBufferDescriptor& desc)
    {
        return createChecked<NativeBuffer>("create buffer", [&] { return wgpuDeviceCreateBuffer(device.get(), &desc); });
    }

    void* Context::map(WGPUBuffer buffer, CpuAccessMode access, uint64_t size)
    {
        struct Result
        {
            std::atomic<WGPUMapAsyncStatus> status{};
            std::string message;
        } result;

        WGPUBufferMapCallbackInfo callback = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
        callback.mode = WGPUCallbackMode_AllowSpontaneous;
        callback.userdata1 = &result;
        callback.callback = [](WGPUMapAsyncStatus status, WGPUStringView message, void* userdata, void*) {
            auto& target = *static_cast<Result*>(userdata);
            target.message = readString(message);
            target.status.store(status, std::memory_order_release);
        };

        {
            std::unique_lock lock(queueMutex);
            if (mappedBuffers.count(buffer) != 0 ||
                size > std::numeric_limits<size_t>::max())
            {
                lock.unlock();
                error("WebGPU buffer is already mapped or its size exceeds the host address space");
                return nullptr;
            }

            size_t mapSize = size_t(size);
            WGPUMapMode mode = access == CpuAccessMode::Read ? WGPUMapMode_Read : WGPUMapMode_Write;
            wgpuBufferMapAsync(buffer, mode, 0, mapSize, callback);
            while (result.status.load(std::memory_order_acquire) == WGPUMapAsyncStatus(0))
                wgpuDevicePoll(device.get(), true, nullptr);
            if (result.status.load(std::memory_order_relaxed) == WGPUMapAsyncStatus_Success)
            {
                void* data = access == CpuAccessMode::Read
                    ? const_cast<void*>(wgpuBufferGetConstMappedRange(buffer, 0, mapSize))
                    : wgpuBufferGetMappedRange(buffer, 0, mapSize);
                if (data)
                {
                    wgpuBufferAddRef(buffer);
                    mappedBuffers.emplace(buffer, NativeBuffer(buffer));
                    return data;
                }
                wgpuBufferUnmap(buffer);
            }
        }

        error("WebGPU buffer map failed: " + result.message);
        return nullptr;
    }

    WGPUTextureFormat convertFormat(Format format)
    {
        switch (format)
        {
        case Format::R8_UINT: return WGPUTextureFormat_R8Uint;
        case Format::R8_SINT: return WGPUTextureFormat_R8Sint;
        case Format::R8_UNORM: return WGPUTextureFormat_R8Unorm;
        case Format::R8_SNORM: return WGPUTextureFormat_R8Snorm;
        case Format::RG8_UINT: return WGPUTextureFormat_RG8Uint;
        case Format::RG8_SINT: return WGPUTextureFormat_RG8Sint;
        case Format::RG8_UNORM: return WGPUTextureFormat_RG8Unorm;
        case Format::RG8_SNORM: return WGPUTextureFormat_RG8Snorm;
        case Format::R16_UINT: return WGPUTextureFormat_R16Uint;
        case Format::R16_SINT: return WGPUTextureFormat_R16Sint;
        case Format::R16_UNORM: return WGPUTextureFormat_R16Unorm;
        case Format::R16_SNORM: return WGPUTextureFormat_R16Snorm;
        case Format::R16_FLOAT: return WGPUTextureFormat_R16Float;
        case Format::RGBA8_UINT: return WGPUTextureFormat_RGBA8Uint;
        case Format::RGBA8_SINT: return WGPUTextureFormat_RGBA8Sint;
        case Format::RGBA8_UNORM: return WGPUTextureFormat_RGBA8Unorm;
        case Format::RGBA8_SNORM: return WGPUTextureFormat_RGBA8Snorm;
        case Format::BGRA8_UNORM: return WGPUTextureFormat_BGRA8Unorm;
        case Format::SRGBA8_UNORM: return WGPUTextureFormat_RGBA8UnormSrgb;
        case Format::SBGRA8_UNORM: return WGPUTextureFormat_BGRA8UnormSrgb;
        case Format::R10G10B10A2_UNORM: return WGPUTextureFormat_RGB10A2Unorm;
        case Format::R11G11B10_FLOAT: return WGPUTextureFormat_RG11B10Ufloat;
        case Format::RG16_UINT: return WGPUTextureFormat_RG16Uint;
        case Format::RG16_SINT: return WGPUTextureFormat_RG16Sint;
        case Format::RG16_UNORM: return WGPUTextureFormat_RG16Unorm;
        case Format::RG16_SNORM: return WGPUTextureFormat_RG16Snorm;
        case Format::RG16_FLOAT: return WGPUTextureFormat_RG16Float;
        case Format::R32_UINT: return WGPUTextureFormat_R32Uint;
        case Format::R32_SINT: return WGPUTextureFormat_R32Sint;
        case Format::R32_FLOAT: return WGPUTextureFormat_R32Float;
        case Format::RGBA16_UINT: return WGPUTextureFormat_RGBA16Uint;
        case Format::RGBA16_SINT: return WGPUTextureFormat_RGBA16Sint;
        case Format::RGBA16_FLOAT: return WGPUTextureFormat_RGBA16Float;
        case Format::RGBA16_UNORM: return WGPUTextureFormat_RGBA16Unorm;
        case Format::RGBA16_SNORM: return WGPUTextureFormat_RGBA16Snorm;
        case Format::RG32_UINT: return WGPUTextureFormat_RG32Uint;
        case Format::RG32_SINT: return WGPUTextureFormat_RG32Sint;
        case Format::RG32_FLOAT: return WGPUTextureFormat_RG32Float;
        case Format::RGBA32_UINT: return WGPUTextureFormat_RGBA32Uint;
        case Format::RGBA32_SINT: return WGPUTextureFormat_RGBA32Sint;
        case Format::RGBA32_FLOAT: return WGPUTextureFormat_RGBA32Float;
        case Format::D16: return WGPUTextureFormat_Depth16Unorm;
        case Format::D24S8: return WGPUTextureFormat_Depth24PlusStencil8;
        case Format::D32: return WGPUTextureFormat_Depth32Float;
        case Format::D32S8: return WGPUTextureFormat_Depth32FloatStencil8;
        case Format::BC1_UNORM: return WGPUTextureFormat_BC1RGBAUnorm;
        case Format::BC1_UNORM_SRGB: return WGPUTextureFormat_BC1RGBAUnormSrgb;
        case Format::BC2_UNORM: return WGPUTextureFormat_BC2RGBAUnorm;
        case Format::BC2_UNORM_SRGB: return WGPUTextureFormat_BC2RGBAUnormSrgb;
        case Format::BC3_UNORM: return WGPUTextureFormat_BC3RGBAUnorm;
        case Format::BC3_UNORM_SRGB: return WGPUTextureFormat_BC3RGBAUnormSrgb;
        case Format::BC4_UNORM: return WGPUTextureFormat_BC4RUnorm;
        case Format::BC4_SNORM: return WGPUTextureFormat_BC4RSnorm;
        case Format::BC5_UNORM: return WGPUTextureFormat_BC5RGUnorm;
        case Format::BC5_SNORM: return WGPUTextureFormat_BC5RGSnorm;
        case Format::BC6H_UFLOAT: return WGPUTextureFormat_BC6HRGBUfloat;
        case Format::BC6H_SFLOAT: return WGPUTextureFormat_BC6HRGBFloat;
        case Format::BC7_UNORM: return WGPUTextureFormat_BC7RGBAUnorm;
        case Format::BC7_UNORM_SRGB: return WGPUTextureFormat_BC7RGBAUnormSrgb;
        default: return WGPUTextureFormat_Undefined;
        }
    }

    WGPUTextureDimension textureDimension(TextureDimension dimension)
    {
        if (dimension == TextureDimension::Texture1D)
            return WGPUTextureDimension_1D;
        if (dimension == TextureDimension::Texture3D)
            return WGPUTextureDimension_3D;
        return WGPUTextureDimension_2D;
    }

    WGPUTextureViewDimension convertViewDimension(TextureDimension dimension)
    {
        switch (dimension)
        {
        case TextureDimension::Texture1D: return WGPUTextureViewDimension_1D;
        case TextureDimension::Texture2D:
        case TextureDimension::Texture2DMS: return WGPUTextureViewDimension_2D;
        case TextureDimension::Texture2DArray: return WGPUTextureViewDimension_2DArray;
        case TextureDimension::TextureCube: return WGPUTextureViewDimension_Cube;
        case TextureDimension::TextureCubeArray: return WGPUTextureViewDimension_CubeArray;
        case TextureDimension::Texture3D: return WGPUTextureViewDimension_3D;
        default: return WGPUTextureViewDimension_Undefined;
        }
    }

    WGPUTextureAspect copyAspect(Format format)
    {
        return format == Format::D16 || format == Format::D32 ? WGPUTextureAspect_DepthOnly : WGPUTextureAspect_All;
    }

    uint64_t align(uint64_t value, uint64_t alignment)
    {
        return (value + alignment - 1) & ~(alignment - 1);
    }

    bool resolveSlice(const TextureDesc& desc, const TextureSlice& requested, TextureSlice& resolved)
    {
        if (requested.mipLevel >= desc.mipLevels || requested.arraySlice >= layerCount(desc))
            return false;

        TextureSlice full = TextureSlice().setMipLevel(requested.mipLevel).resolve(desc);
        resolved = requested.resolve(desc);
        const auto fits = [](uint32_t offset, uint32_t size, uint32_t total) {
            return size != 0 && offset < total && size <= total - offset;
        };
        return fits(resolved.x, resolved.width, full.width) && fits(resolved.y, resolved.height, full.height) &&
            fits(resolved.z, resolved.depth, full.depth);
    }

    Device::Device(const DeviceDesc& desc)
        : context(std::make_shared<Context>(desc))
    {
    }

    DeviceHandle createDevice(const DeviceDesc& desc)
    {
        if (!desc.device)
        {
            if (desc.errorCB)
                desc.errorCB->message(MessageSeverity::Error, "WebGPU requires an application-created device");
            return nullptr;
        }

        auto device = RefCountPtr<Device>::Create(new Device(desc));
        if (!device->context->queue)
        {
            device->context->error("WebGPU device has no queue");
            return nullptr;
        }
        return device;
    }

    Device::Unsupported Device::unsupported(std::string_view operation) const
    {
        context->error("WebGPU does not support " + std::string(operation));
        return {};
    }

    Object Device::getNativeObject(ObjectType type)
    {
        return type == ObjectTypes::WebGPU_Device ? context->device.get() : nullptr;
    }

    Object Device::getNativeQueue(ObjectType type, CommandQueue queue)
    {
        return type == ObjectTypes::WebGPU_Queue && queue == CommandQueue::Graphics ? context->queue.get() : nullptr;
    }

    BufferHandle Device::createBuffer(const BufferDesc& desc)
    {
        WGPUBufferUsage usage = bufferUsage(*context, desc);
        if (!validBufferDesc(desc) || usage == WGPUBufferUsage_None || desc.byteSize > context->limits.maxBufferSize)
        {
            context->error("Unsupported WebGPU buffer descriptor");
            return nullptr;
        }

        WGPUBufferDescriptor nativeDesc = WGPU_BUFFER_DESCRIPTOR_INIT;
        nativeDesc.label = nativeString(desc.debugName);
        nativeDesc.usage = usage;
        nativeDesc.size = align(desc.byteSize, 4);
        auto buffer = RefCountPtr<Buffer>::Create(new Buffer(context, desc));
        buffer->native = context->createBuffer(nativeDesc);
        return buffer->native ? BufferHandle(buffer) : nullptr;
    }

    BufferHandle Device::createHandleForNativeBuffer(ObjectType type, Object object, const BufferDesc& desc)
    {
        WGPUBuffer buffer = object;
        WGPUBufferUsage required = bufferUsage(*context, desc);
        if (desc.cpuAccess == CpuAccessMode::None)
            required &= ~(WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst);
        if (type != ObjectTypes::WebGPU_Buffer || !buffer || !validBufferDesc(desc) ||
            desc.byteSize > wgpuBufferGetSize(buffer) || (wgpuBufferGetUsage(buffer) & required) != required ||
            (desc.cpuAccess != CpuAccessMode::None && required == WGPUBufferUsage_None))
        {
            context->error("Invalid WebGPU native buffer or incompatible descriptor");
            return nullptr;
        }

        auto result = RefCountPtr<Buffer>::Create(new Buffer(context, desc));
        wgpuBufferAddRef(buffer);
        result->native.reset(buffer);
        return result;
    }

    void* Device::mapBuffer(IBuffer* resource, CpuAccessMode access)
    {
        auto* buffer = cast<Buffer>(resource, context.get());
        if (!buffer || access == CpuAccessMode::None || access != buffer->desc.cpuAccess)
        {
            context->error("Invalid WebGPU buffer or map access");
            return nullptr;
        }
        return context->map(buffer->native.get(), access, align(buffer->desc.byteSize, 4));
    }

    void Context::unmap(WGPUBuffer buffer)
    {
        std::lock_guard lock(queueMutex);
        const auto mapped = mappedBuffers.find(buffer);
        if (mapped != mappedBuffers.end())
        {
            wgpuBufferUnmap(buffer);
            mappedBuffers.erase(mapped);
        }
    }

    void Device::unmapBuffer(IBuffer* resource)
    {
        auto* buffer = cast<Buffer>(resource, context.get());
        if (buffer)
            context->unmap(buffer->native.get());
        else
            context->error("Invalid WebGPU buffer for unmap");
    }

    TextureHandle Device::createTexture(const TextureDesc& desc)
    {
        FormatSupport support = queryFormatSupport(desc.format);
        if (!validTextureShape(desc) || !(support & FormatSupport::Texture) ||
            desc.isVirtual || desc.isTiled || desc.isShadingRateSurface ||
            desc.sharedResourceFlags != SharedResourceFlags::None || !desc.defaultComponentMapping.isIdentity() ||
            (desc.isUAV && (desc.sampleCount != 1 || !(support & FormatSupport::ShaderUavStore))) ||
            (desc.isRenderTarget && !(support & (FormatSupport::RenderTarget | FormatSupport::DepthStencil))))
        {
            context->error("Unsupported WebGPU texture descriptor");
            return nullptr;
        }

        WGPUTextureDescriptor nativeDesc = WGPU_TEXTURE_DESCRIPTOR_INIT;
        nativeDesc.label = nativeString(desc.debugName);
        nativeDesc.dimension = textureDimension(desc.dimension);
        nativeDesc.format = convertFormat(desc.format);
        nativeDesc.size = { desc.width, desc.height, nativeTextureDepth(desc) };
        nativeDesc.mipLevelCount = desc.mipLevels;
        nativeDesc.sampleCount = desc.sampleCount;
        nativeDesc.usage = textureBindingUsage(desc);
        if (desc.sampleCount == 1)
            nativeDesc.usage |= WGPUTextureUsage_CopyDst | WGPUTextureUsage_CopySrc;

        WGPUTextureFormat compatible = compatibleViewFormat(desc.format);
        if (desc.isTypeless && compatible != WGPUTextureFormat_Undefined)
        {
            nativeDesc.viewFormatCount = 1;
            nativeDesc.viewFormats = &compatible;
        }

        auto result = RefCountPtr<Texture>::Create(new Texture(context, desc));
        result->native = context->createChecked<NativeTexture>("create texture",
            [&] { return wgpuDeviceCreateTexture(context->device.get(), &nativeDesc); });
        return result->native ? TextureHandle(result) : nullptr;
    }

    TextureHandle Device::createHandleForNativeTexture(ObjectType type, Object object, const TextureDesc& desc)
    {
        WGPUTexture texture = object;
        WGPUTextureUsage required = textureBindingUsage(desc);
        if (type != ObjectTypes::WebGPU_Texture || !texture || !validTextureShape(desc) ||
            desc.isVirtual || desc.isTiled || desc.isShadingRateSurface ||
            desc.sharedResourceFlags != SharedResourceFlags::None || !desc.defaultComponentMapping.isIdentity() ||
            (wgpuTextureGetUsage(texture) & required) != required ||
            convertFormat(desc.format) != wgpuTextureGetFormat(texture) ||
            textureDimension(desc.dimension) != wgpuTextureGetDimension(texture) ||
            desc.width != wgpuTextureGetWidth(texture) || desc.height != wgpuTextureGetHeight(texture) ||
            nativeTextureDepth(desc) != wgpuTextureGetDepthOrArrayLayers(texture) ||
            desc.mipLevels != wgpuTextureGetMipLevelCount(texture) || desc.sampleCount != wgpuTextureGetSampleCount(texture))
        {
            context->error("Invalid WebGPU native texture or incompatible descriptor");
            return nullptr;
        }

        auto result = RefCountPtr<Texture>::Create(new Texture(context, desc));
        wgpuTextureAddRef(texture);
        result->native.reset(texture);
        return result;
    }

    NativeView Texture::createView(Format format, TextureSubresourceSet set, TextureDimension dimension,
        WGPUTextureAspect aspect, WGPUTextureUsage usage)
    {
        if (set.baseMipLevel >= desc.mipLevels || set.baseArraySlice >= layerCount(desc))
        {
            context->error("Invalid WebGPU texture view subresource range");
            return {};
        }

        if (set.numMipLevels == TextureSubresourceSet::AllMipLevels)
            set.numMipLevels = desc.mipLevels - set.baseMipLevel;
        if (set.numArraySlices == TextureSubresourceSet::AllArraySlices)
            set.numArraySlices = layerCount(desc) - set.baseArraySlice;

        WGPUTextureViewDescriptor nativeDesc = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
        nativeDesc.dimension = convertViewDimension(dimension == TextureDimension::Unknown ? desc.dimension : dimension);
        nativeDesc.format = format == Format::UNKNOWN || format == desc.format
            ? WGPUTextureFormat_Undefined : convertFormat(format);
        nativeDesc.aspect = aspect;
        nativeDesc.usage = usage;
        nativeDesc.baseMipLevel = set.baseMipLevel;
        nativeDesc.mipLevelCount = set.numMipLevels;
        nativeDesc.baseArrayLayer = set.baseArraySlice;
        nativeDesc.arrayLayerCount = textureDimension(desc.dimension) == WGPUTextureDimension_3D
            ? WGPU_ARRAY_LAYER_COUNT_UNDEFINED : set.numArraySlices;
        if (nativeDesc.dimension == WGPUTextureViewDimension_Undefined ||
            (format != Format::UNKNOWN && format != desc.format && nativeDesc.format == WGPUTextureFormat_Undefined))
        {
            context->error("Unsupported WebGPU texture view dimension or format");
            return {};
        }
        return context->createChecked<NativeView>("create texture view",
            [&] { return wgpuTextureCreateView(native.get(), &nativeDesc); });
    }

    Object Texture::getNativeView(ObjectType type, Format format, TextureSubresourceSet subresources,
        TextureDimension dimension, bool, std::optional<ComponentMapping> swizzle)
    {
        if (type != ObjectTypes::WebGPU_TextureView)
            return nullptr;
        if (!resolveComponentMapping(swizzle, desc.defaultComponentMapping).isIdentity())
        {
            context->error("WebGPU texture view swizzles are unavailable");
            return nullptr;
        }

        auto view = createView(format, subresources, dimension, WGPUTextureAspect_All);
        if (!view)
            return nullptr;

        auto nativeView = view.get();
        std::lock_guard lock(viewsMutex);
        nativeViews.push_back(std::move(view));
        return nativeView;
    }

    StagingTextureHandle Device::createStagingTexture(const TextureDesc& desc, CpuAccessMode access)
    {
        if (!validTextureShape(desc) || desc.sampleCount != 1 || desc.isVirtual || desc.isTiled ||
            access == CpuAccessMode::None || !(queryFormatSupport(desc.format) & FormatSupport::Texture) ||
            desc.format == Format::D24S8 || desc.format == Format::D32S8 ||
            (desc.format == Format::D32 && access == CpuAccessMode::Write))
        {
            context->error("Unsupported WebGPU staging texture descriptor");
            return nullptr;
        }

        auto texture = RefCountPtr<StagingTexture>::Create(new StagingTexture);
        texture->context = context;
        texture->desc = desc;
        texture->access = access;
        const auto& format = getFormatInfo(desc.format);
        uint64_t total = 0;
        uint64_t maxSize = context->limits.maxBufferSize;
        if (desc.width > context->limits.maxTextureDimension2D || desc.height > context->limits.maxTextureDimension2D ||
            desc.depth > context->limits.maxTextureDimension3D || desc.arraySize > context->limits.maxTextureArrayLayers)
        {
            context->error("WebGPU staging texture exceeds the device's texture size limits");
            return nullptr;
        }

        for (ArraySlice layer = 0; layer < layerCount(desc); ++layer)
        {
            for (MipLevel mip = 0; mip < desc.mipLevels; ++mip)
            {
                const auto slice = TextureSlice().setMipLevel(mip).resolve(desc);
                uint32_t pitch = uint32_t(align(align(slice.width, format.blockSize) / format.blockSize * format.bytesPerBlock, 256));
                uint32_t rows = uint32_t(align(slice.height, format.blockSize) / format.blockSize);
                uint64_t size = uint64_t(pitch) * rows * slice.depth;
                if (size > maxSize - total)
                {
                    context->error("WebGPU staging texture exceeds the device's buffer size limit");
                    return nullptr;
                }
                texture->subresources.push_back({ total, pitch, rows });
                total += size;
            }
        }

        WGPUBufferDescriptor buffer = WGPU_BUFFER_DESCRIPTOR_INIT;
        buffer.label = nativeString(desc.debugName);
        buffer.size = total;
        buffer.usage = access == CpuAccessMode::Read
            ? WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst
            : WGPUBufferUsage_MapWrite | WGPUBufferUsage_CopySrc;
        texture->native = context->createBuffer(buffer);
        return texture->native ? StagingTextureHandle(texture) : nullptr;
    }

    void* Device::mapStagingTexture(IStagingTexture* resource, const TextureSlice& slice, CpuAccessMode access, size_t* rowPitch)
    {
        if (rowPitch)
            *rowPitch = 0;

        auto* texture = cast<StagingTexture>(resource, context.get());
        TextureSlice resolved;
        if (!texture || texture->access != access || !resolveSlice(texture->desc, slice, resolved))
        {
            context->error("Invalid WebGPU staging texture, map access or subresource");
            return nullptr;
        }

        const auto& format = getFormatInfo(texture->desc.format);
        if (resolved.x % format.blockSize || resolved.y % format.blockSize)
        {
            context->error("WebGPU staging texture map origin is not texel block aligned");
            return nullptr;
        }

        auto* data = static_cast<char*>(context->map(texture->native.get(), access, wgpuBufferGetSize(texture->native.get())));
        if (!data)
            return nullptr;

        const auto& subresource = texture->subresource(resolved);
        if (rowPitch)
            *rowPitch = subresource.rowPitch;

        return data + subresource.offset + uint64_t(resolved.z) * subresource.rowPitch * subresource.rows +
            uint64_t(resolved.y / format.blockSize) * subresource.rowPitch +
            uint64_t(resolved.x / format.blockSize) * format.bytesPerBlock;
    }

    void Device::unmapStagingTexture(IStagingTexture* resource)
    {
        auto* texture = cast<StagingTexture>(resource, context.get());
        if (texture)
            context->unmap(texture->native.get());
        else
            context->error("Invalid WebGPU staging texture for unmap");
    }

    bool Device::queryFeatureSupport(Feature feature, void*, size_t)
    {
        switch (feature)
        {
        case Feature::ConstantBufferRanges:
        case Feature::FramebufferLoadStoreOps:
        case Feature::FramebufferColorResolve:
            return true;
        case Feature::DrawIndirectCount:
            return context->hasFeature(WGPUFeatureName(WGPUNativeFeature_MultiDrawIndirectCount));
        case Feature::ConservativeRasterization:
            return context->hasFeature(WGPUFeatureName(WGPUNativeFeature_ConservativeRasterization));
        default:
            return false;
        }
    }

    FormatSupport Device::queryFormatSupport(Format format)
    {
        FormatSupport result = FormatSupport::None;
        if (convertVertexFormat(format) != WGPUVertexFormat(0))
            result = result | FormatSupport::VertexBuffer;
        if (format == Format::R16_UINT || format == Format::R32_UINT)
            result = result | FormatSupport::IndexBuffer;

        if (convertFormat(format) == WGPUTextureFormat_Undefined)
            return result;

        const auto& info = getFormatInfo(format);
        const bool tier1 = context->hasFeature(WGPUFeatureName_TextureFormatsTier1);
        const bool norm16 = format == Format::R16_UNORM || format == Format::R16_SNORM || format == Format::RG16_UNORM ||
            format == Format::RG16_SNORM || format == Format::RGBA16_UNORM || format == Format::RGBA16_SNORM;
        if ((info.blockSize != 1 && !context->hasFeature(WGPUFeatureName_TextureCompressionBC)) ||
            (format == Format::D32S8 && !context->hasFeature(WGPUFeatureName_Depth32FloatStencil8)) ||
            (norm16 && !tier1 && !context->hasFeature(WGPUFeatureName(WGPUNativeFeature_TextureFormat16bitNorm))))
            return result;

        result = result | FormatSupport::Texture | FormatSupport::ShaderLoad;
        if (info.hasDepth)
            return result | FormatSupport::DepthStencil | FormatSupport::ShaderSample;

        const bool float32 = format == Format::R32_FLOAT || format == Format::RG32_FLOAT || format == Format::RGBA32_FLOAT;
        if (info.kind != FormatKind::Integer && (!float32 || context->hasFeature(WGPUFeatureName_Float32Filterable)) &&
            (!norm16 || (format != Format::R16_SNORM && format != Format::RG16_SNORM && format != Format::RGBA16_SNORM)))
            result = result | FormatSupport::ShaderSample;

        if (info.blockSize != 1)
            return result;

        const bool snorm8 = format == Format::R8_SNORM || format == Format::RG8_SNORM || format == Format::RGBA8_SNORM;
        if ((!snorm8 || tier1) && (!norm16 || tier1) &&
            (format != Format::R11G11B10_FLOAT || context->hasFeature(WGPUFeatureName_RG11B10UfloatRenderable)))
        {
            result = result | FormatSupport::RenderTarget;
            if (info.kind != FormatKind::Integer && (!float32 || context->hasFeature(WGPUFeatureName_Float32Blendable)))
                result = result | FormatSupport::Blendable;
        }

        switch (format)
        {
        case Format::R32_UINT:
        case Format::R32_SINT:
        case Format::R32_FLOAT:
        case Format::RG32_UINT:
        case Format::RG32_SINT:
        case Format::RG32_FLOAT:
        case Format::RGBA8_UNORM:
        case Format::RGBA8_SNORM:
        case Format::RGBA8_UINT:
        case Format::RGBA8_SINT:
        case Format::RGBA16_UINT:
        case Format::RGBA16_SINT:
        case Format::RGBA16_FLOAT:
        case Format::RGBA32_UINT:
        case Format::RGBA32_SINT:
        case Format::RGBA32_FLOAT:
            return result | FormatSupport::ShaderUavLoad | FormatSupport::ShaderUavStore;
        case Format::BGRA8_UNORM:
            if (context->hasFeature(WGPUFeatureName_BGRA8UnormStorage))
                result = result | FormatSupport::ShaderUavStore;
            break;
        default:
            break;
        }
        return result;
    }

    CommandListHandle Device::createCommandList(const CommandListParameters& desc)
    {
        if (desc.queueType != CommandQueue::Graphics || desc.lifetimeTracker)
        {
            context->error("WebGPU command lists require the graphics queue and native resource lifetime tracking");
            return nullptr;
        }
        return CommandListHandle::Create(new CommandList(this, desc));
    }

    uint64_t Device::executeCommandLists(ICommandList* const* lists, size_t count, CommandQueue queue)
    {
        if (queue != CommandQueue::Graphics || (count != 0 && !lists))
        {
            context->error("Invalid WebGPU queue or command list array");
            return 0;
        }

        std::vector<WGPUCommandBuffer> commands;
        commands.reserve(count);
        std::unique_lock lock(context->queueMutex);
        for (size_t i = 0; i < count; ++i)
        {
            auto* commandList = cast<CommandList>(lists[i], context.get());
            if (!commandList || !commandList->commandBuffer ||
                std::find(commands.begin(), commands.end(), commandList->commandBuffer.get()) != commands.end())
            {
                lock.unlock();
                context->error("WebGPU submits each valid, closed command list at most once");
                return 0;
            }

            for (const auto& buffer : commandList->mappedBuffers)
            {
                if (context->mappedBuffers.count(buffer.first) != 0)
                {
                    lock.unlock();
                    context->error("A WebGPU command list references a mapped buffer");
                    return 0;
                }
            }

            commands.push_back(commandList->commandBuffer.get());
        }

        if (!commands.empty())
            lastSubmission = wgpuQueueSubmitForIndex(context->queue.get(), commands.size(), commands.data());
        for (size_t i = 0; i < count; ++i)
        {
            auto& list = *static_cast<CommandList*>(lists[i]);
            list.commandBuffer.reset();
            list.mappedBuffers.clear();
            list.memoryUsage = {};
        }
        return lastSubmission;
    }

    void Device::queueWaitForCommandList(CommandQueue waitQueue, CommandQueue executionQueue, uint64_t instance)
    {
        std::unique_lock lock(context->queueMutex);
        if (waitQueue != CommandQueue::Graphics || executionQueue != CommandQueue::Graphics || instance > lastSubmission)
        {
            lock.unlock();
            context->error("Invalid WebGPU queue or submission index");
        }
        // Commands on the single queue execute in submission order.
    }

    bool Device::waitForIdle()
    {
        return wgpuDevicePoll(context->device.get(), true, nullptr);
    }

    void Device::runGarbageCollection()
    {
        wgpuDevicePoll(context->device.get(), false, nullptr);
    }

    EventQueryHandle Device::createEventQuery()
    {
        auto query = RefCountPtr<EventQuery>::Create(new EventQuery);
        query->context = context;
        return query;
    }

    void Device::setEventQuery(IEventQuery* resource, CommandQueue queue)
    {
        auto* query = cast<EventQuery>(resource, context.get());
        if (!query || queue != CommandQueue::Graphics)
        {
            context->error("Invalid WebGPU event query or queue");
            return;
        }

        using Completion = std::shared_ptr<std::atomic<WGPUQueueWorkDoneStatus>>;
        auto completion = std::make_shared<std::atomic<WGPUQueueWorkDoneStatus>>();
        WGPUQueueWorkDoneCallbackInfo callback = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
        callback.mode = WGPUCallbackMode_AllowSpontaneous;
        callback.userdata1 = new Completion(completion);
        callback.callback = [](WGPUQueueWorkDoneStatus status, WGPUStringView, void* userdata, void*) {
            std::unique_ptr<Completion> state(static_cast<Completion*>(userdata));
            (*state)->store(status, std::memory_order_release);
        };
        {
            std::lock_guard lock(context->queueMutex);
            wgpuQueueOnSubmittedWorkDone(context->queue.get(), callback);
        }
        query->completion = std::move(completion);
    }

    bool Device::pollEventQuery(IEventQuery* resource)
    {
        auto* query = cast<EventQuery>(resource, context.get());
        if (!query || !query->completion)
            return false;
        runGarbageCollection();
        return query->completion->load(std::memory_order_acquire) == WGPUQueueWorkDoneStatus_Success;
    }

    void Device::waitEventQuery(IEventQuery* resource)
    {
        auto* query = cast<EventQuery>(resource, context.get());
        if (!query || !query->completion)
        {
            context->error("WebGPU event query must be set before waiting");
            return;
        }

        while (query->completion->load(std::memory_order_acquire) == WGPUQueueWorkDoneStatus(0))
            wgpuDevicePoll(context->device.get(), true, nullptr);

        if (query->completion->load(std::memory_order_relaxed) != WGPUQueueWorkDoneStatus_Success)
            context->error("WebGPU event query failed");
    }

    void Device::resetEventQuery(IEventQuery* resource)
    {
        auto* query = cast<EventQuery>(resource, context.get());
        if (query)
            query->completion.reset();
        else
            context->error("Invalid WebGPU event query");
    }
}
