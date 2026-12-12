#include "webgpu-backend.h"
#include "../common/framebuffer.h"

#include <cmath>

namespace nvrhi::webgpu
{
    namespace
    {
        bool supportsColorResolve(const Context& context, WGPUTextureFormat format)
        {
            switch (format)
            {
            case WGPUTextureFormat_R8Unorm:
            case WGPUTextureFormat_RG8Unorm:
            case WGPUTextureFormat_RGBA8Unorm:
            case WGPUTextureFormat_RGBA8UnormSrgb:
            case WGPUTextureFormat_BGRA8Unorm:
            case WGPUTextureFormat_BGRA8UnormSrgb:
            case WGPUTextureFormat_R16Float:
            case WGPUTextureFormat_RG16Float:
            case WGPUTextureFormat_RGBA16Float:
            case WGPUTextureFormat_RGB10A2Unorm:
                return true;
            case WGPUTextureFormat_RG11B10Ufloat:
                return context.hasFeature(WGPUFeatureName_RG11B10UfloatRenderable);
            default:
                return false;
            }
        }

        bool bindingNumber(const BindingLayoutDesc& desc, const BindingLayoutItem& item, uint32_t limit, uint32_t& number)
        {
            uint32_t offset;
            switch (item.type)
            {
            case ResourceType::Texture_SRV:
            case ResourceType::StructuredBuffer_SRV:
            case ResourceType::RawBuffer_SRV:
                offset = desc.bindingOffsets.shaderResource;
                break;
            case ResourceType::Texture_UAV:
            case ResourceType::StructuredBuffer_UAV:
            case ResourceType::RawBuffer_UAV:
                offset = desc.bindingOffsets.unorderedAccess;
                break;
            case ResourceType::Sampler:
                offset = desc.bindingOffsets.sampler;
                break;
            case ResourceType::ConstantBuffer:
                offset = desc.bindingOffsets.constantBuffer;
                break;
            default:
                return false;
            }

            uint64_t binding = uint64_t(offset) + item.slot;
            if (item.getArraySize() != 1 || binding >= limit)
                return false;

            number = uint32_t(binding);
            return true;
        }

        WGPUAddressMode convertAddressMode(SamplerAddressMode mode)
        {
            switch (mode)
            {
            case SamplerAddressMode::Clamp: return WGPUAddressMode_ClampToEdge;
            case SamplerAddressMode::Wrap: return WGPUAddressMode_Repeat;
            case SamplerAddressMode::Mirror: return WGPUAddressMode_MirrorRepeat;
            default: return WGPUAddressMode_Undefined;
            }
        }

        WGPUCompareFunction convertCompare(ComparisonFunc compare)
        {
            switch (compare)
            {
            case ComparisonFunc::Never: return WGPUCompareFunction_Never;
            case ComparisonFunc::Less: return WGPUCompareFunction_Less;
            case ComparisonFunc::Equal: return WGPUCompareFunction_Equal;
            case ComparisonFunc::LessOrEqual: return WGPUCompareFunction_LessEqual;
            case ComparisonFunc::Greater: return WGPUCompareFunction_Greater;
            case ComparisonFunc::NotEqual: return WGPUCompareFunction_NotEqual;
            case ComparisonFunc::GreaterOrEqual: return WGPUCompareFunction_GreaterEqual;
            case ComparisonFunc::Always: return WGPUCompareFunction_Always;
            default: return WGPUCompareFunction_Undefined;
            }
        }

        template<typename Getter>
        bool getPipelineBindings(Context& context, PipelineBindings& result, const BindingLayoutVector& layouts, Getter getter)
        {
            for (size_t i = 0; i < layouts.size(); ++i)
            {
                if (layouts[i]->getDesc()->bindings.empty())
                {
                    result.nativeLayouts.emplace_back();
                    continue;
                }

                auto layout = context.createChecked<NativeBindGroupLayout>("get pipeline bind group layout",
                    [&] { return getter(result.groups[i]); });
                if (!layout)
                    return false;
                result.nativeLayouts.push_back(std::move(layout));
            }
            return true;
        }
    }

    void Shader::getBytecode(const void** bytecode, size_t* size) const
    {
        if (bytecode)
            *bytecode = source.data();
        if (size)
            *size = source.size();
    }

    ShaderHandle Device::createShader(const ShaderDesc& desc, const void* binary, size_t size)
    {
        if (!binary || size == 0 || desc.entryName.empty() || desc.hlslExtensionsUAV != -1 ||
            desc.numCustomSemantics != 0 || desc.useSpecificShaderExt || desc.fastGSFlags != FastGeometryShaderFlags(0) ||
            desc.pCoordinateSwizzling ||
            (desc.shaderType != ShaderType::Vertex && desc.shaderType != ShaderType::Pixel && desc.shaderType != ShaderType::Compute))
        {
            context->error("WebGPU requires a WGSL vertex, fragment or compute shader");
            return nullptr;
        }

        auto shader = RefCountPtr<Shader>::Create(new Shader(context, desc));
        shader->source.assign(static_cast<const char*>(binary), size);
        std::string_view code(shader->source);
        if (code.back() == '\0')
            code.remove_suffix(1);
        if (code.empty() || code.find('\0') != std::string_view::npos)
        {
            context->error("WebGPU shader bytecode must contain WGSL source text");
            return nullptr;
        }

        WGPUShaderSourceWGSL source = WGPU_SHADER_SOURCE_WGSL_INIT;
        source.code = nativeString(code);
        WGPUShaderModuleDescriptor nativeDesc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
        nativeDesc.nextInChain = &source.chain;
        nativeDesc.label = nativeString(desc.debugName);
        using NativeShader = decltype(shader->native);
        shader->native = context->createChecked<NativeShader>("create WGSL shader",
            [&] { return wgpuDeviceCreateShaderModule(context->device.get(), &nativeDesc); });
        return shader->native ? ShaderHandle(shader) : nullptr;
    }

    SamplerHandle Device::createSampler(const SamplerDesc& desc)
    {
        WGPUSamplerDescriptor nativeDesc = WGPU_SAMPLER_DESCRIPTOR_INIT;
        nativeDesc.addressModeU = convertAddressMode(desc.addressU);
        nativeDesc.addressModeV = convertAddressMode(desc.addressV);
        nativeDesc.addressModeW = convertAddressMode(desc.addressW);
        if (nativeDesc.addressModeU == WGPUAddressMode_Undefined || nativeDesc.addressModeV == WGPUAddressMode_Undefined ||
            nativeDesc.addressModeW == WGPUAddressMode_Undefined || desc.mipBias != 0 ||
            !std::isfinite(desc.maxAnisotropy) || desc.maxAnisotropy < 1.f || desc.maxAnisotropy > 16.f ||
            desc.reductionType == SamplerReductionType::Minimum || desc.reductionType == SamplerReductionType::Maximum)
        {
            context->error("Unsupported WebGPU sampler descriptor");
            return nullptr;
        }

        nativeDesc.minFilter = desc.minFilter ? WGPUFilterMode_Linear : WGPUFilterMode_Nearest;
        nativeDesc.magFilter = desc.magFilter ? WGPUFilterMode_Linear : WGPUFilterMode_Nearest;
        nativeDesc.mipmapFilter = desc.mipFilter ? WGPUMipmapFilterMode_Linear : WGPUMipmapFilterMode_Nearest;
        nativeDesc.maxAnisotropy = uint16_t(desc.maxAnisotropy);
        if (desc.reductionType == SamplerReductionType::Comparison)
            nativeDesc.compare = WGPUCompareFunction_Less;

        auto sampler = RefCountPtr<Sampler>::Create(new Sampler(context, desc));
        sampler->native = context->createChecked<decltype(sampler->native)>("create sampler",
            [&] { return wgpuDeviceCreateSampler(context->device.get(), &nativeDesc); });
        return sampler->native ? SamplerHandle(sampler) : nullptr;
    }

    WGPUVertexFormat convertVertexFormat(Format format)
    {
        switch (format)
        {
        case Format::R8_UINT: return WGPUVertexFormat_Uint8;
        case Format::R8_SINT: return WGPUVertexFormat_Sint8;
        case Format::R8_UNORM: return WGPUVertexFormat_Unorm8;
        case Format::R8_SNORM: return WGPUVertexFormat_Snorm8;
        case Format::RG8_UINT: return WGPUVertexFormat_Uint8x2;
        case Format::RG8_SINT: return WGPUVertexFormat_Sint8x2;
        case Format::RG8_UNORM: return WGPUVertexFormat_Unorm8x2;
        case Format::RG8_SNORM: return WGPUVertexFormat_Snorm8x2;
        case Format::RGBA8_UINT: return WGPUVertexFormat_Uint8x4;
        case Format::RGBA8_SINT: return WGPUVertexFormat_Sint8x4;
        case Format::RGBA8_UNORM: return WGPUVertexFormat_Unorm8x4;
        case Format::RGBA8_SNORM: return WGPUVertexFormat_Snorm8x4;
        case Format::BGRA8_UNORM: return WGPUVertexFormat_Unorm8x4BGRA;
        case Format::R16_UINT: return WGPUVertexFormat_Uint16;
        case Format::R16_SINT: return WGPUVertexFormat_Sint16;
        case Format::R16_UNORM: return WGPUVertexFormat_Unorm16;
        case Format::R16_SNORM: return WGPUVertexFormat_Snorm16;
        case Format::R16_FLOAT: return WGPUVertexFormat_Float16;
        case Format::RG16_UINT: return WGPUVertexFormat_Uint16x2;
        case Format::RG16_SINT: return WGPUVertexFormat_Sint16x2;
        case Format::RG16_UNORM: return WGPUVertexFormat_Unorm16x2;
        case Format::RG16_SNORM: return WGPUVertexFormat_Snorm16x2;
        case Format::RG16_FLOAT: return WGPUVertexFormat_Float16x2;
        case Format::RGBA16_UINT: return WGPUVertexFormat_Uint16x4;
        case Format::RGBA16_SINT: return WGPUVertexFormat_Sint16x4;
        case Format::RGBA16_UNORM: return WGPUVertexFormat_Unorm16x4;
        case Format::RGBA16_SNORM: return WGPUVertexFormat_Snorm16x4;
        case Format::RGBA16_FLOAT: return WGPUVertexFormat_Float16x4;
        case Format::R32_UINT: return WGPUVertexFormat_Uint32;
        case Format::R32_SINT: return WGPUVertexFormat_Sint32;
        case Format::R32_FLOAT: return WGPUVertexFormat_Float32;
        case Format::RG32_UINT: return WGPUVertexFormat_Uint32x2;
        case Format::RG32_SINT: return WGPUVertexFormat_Sint32x2;
        case Format::RG32_FLOAT: return WGPUVertexFormat_Float32x2;
        case Format::RGB32_UINT: return WGPUVertexFormat_Uint32x3;
        case Format::RGB32_SINT: return WGPUVertexFormat_Sint32x3;
        case Format::RGB32_FLOAT: return WGPUVertexFormat_Float32x3;
        case Format::RGBA32_UINT: return WGPUVertexFormat_Uint32x4;
        case Format::RGBA32_SINT: return WGPUVertexFormat_Sint32x4;
        case Format::RGBA32_FLOAT: return WGPUVertexFormat_Float32x4;
        case Format::R10G10B10A2_UNORM: return WGPUVertexFormat_Unorm10_10_10_2;
        default: return WGPUVertexFormat(0);
        }
    }

    InputLayoutHandle Device::createInputLayout(const VertexAttributeDesc* attributes, uint32_t count)
    {
        if (count != 0 && !attributes)
        {
            context->error("Invalid WebGPU vertex attribute array");
            return nullptr;
        }

        auto layout = RefCountPtr<InputLayout>::Create(new InputLayout);
        layout->context = context;
        uint32_t location = 0;
        for (uint32_t index = 0; index < count; ++index)
        {
            const auto& src = attributes[index];
            WGPUVertexFormat format = convertVertexFormat(src.format);
            if (src.bufferIndex >= context->limits.maxVertexBuffers || src.arraySize == 0 ||
                src.arraySize > context->limits.maxVertexAttributes - location || format == WGPUVertexFormat(0))
            {
                context->error("Unsupported WebGPU vertex attribute format, array size or buffer index");
                return nullptr;
            }

            if (src.bufferIndex >= layout->buffers.size())
            {
                layout->buffers.resize(size_t(src.bufferIndex) + 1);
                layout->nativeAttributes.resize(layout->buffers.size());
            }

            auto& targetBuffer = layout->buffers[src.bufferIndex];
            auto& targetAttributes = layout->nativeAttributes[src.bufferIndex];
            WGPUVertexStepMode stepMode = src.isInstanced ? WGPUVertexStepMode_Instance : WGPUVertexStepMode_Vertex;
            if (!targetAttributes.empty() && (targetBuffer.arrayStride != src.elementStride || targetBuffer.stepMode != stepMode))
            {
                context->error("WebGPU vertex attributes in one buffer require matching stride and step mode");
                return nullptr;
            }

            targetBuffer.arrayStride = src.elementStride;
            targetBuffer.stepMode = stepMode;
            for (uint32_t element = 0; element < src.arraySize; ++element)
            {
                WGPUVertexAttribute attribute = WGPU_VERTEX_ATTRIBUTE_INIT;
                attribute.format = format;
                attribute.shaderLocation = location++;
                attribute.offset = uint64_t(src.offset) + uint64_t(element) * getFormatInfo(src.format).bytesPerBlock;
                targetAttributes.push_back(attribute);
            }
            layout->attributes.push_back(src);
        }

        for (size_t index = 0; index < layout->buffers.size(); ++index)
        {
            layout->buffers[index].attributeCount = layout->nativeAttributes[index].size();
            layout->buffers[index].attributes = layout->nativeAttributes[index].data();
        }
        return layout;
    }

    BindingLayoutHandle Device::createBindingLayout(const BindingLayoutDesc& desc)
    {
        if (!(desc.visibility & (ShaderType::Vertex | ShaderType::Pixel | ShaderType::Compute)) ||
            (desc.registerSpaceIsDescriptorSet && desc.registerSpace >= context->limits.maxBindGroups) ||
            (!desc.registerSpaceIsDescriptorSet && desc.registerSpace != 0))
        {
            context->error("Unsupported WebGPU binding layout visibility or bind group index");
            return nullptr;
        }

        auto layout = RefCountPtr<BindingLayout>::Create(new BindingLayout);
        layout->context = context;
        layout->desc = desc;
        for (const auto& item : desc.bindings)
        {
            uint32_t number;
            if (!bindingNumber(desc, item, context->limits.maxBindingsPerBindGroup, number) ||
                std::find(layout->nativeBindings.begin(), layout->nativeBindings.end(), number) != layout->nativeBindings.end())
            {
                context->error("Unsupported or duplicate WebGPU binding number, type or array size");
                return nullptr;
            }
            layout->nativeBindings.push_back(number);
        }
        return layout;
    }

    BindingSetHandle Device::createBindingSet(const BindingSetDesc& desc, IBindingLayout* resource)
    {
        auto* layout = cast<BindingLayout>(resource, context.get());
        if (!layout || layout->desc.bindings.size() != desc.bindings.size())
        {
            context->error("WebGPU binding set requires a matching ordinary binding layout");
            return nullptr;
        }

        auto set = RefCountPtr<BindingSet>::Create(new BindingSet);
        set->context = context;
        set->desc = desc;
        set->layout = layout;

        for (size_t index = 0; index < layout->desc.bindings.size(); ++index)
        {
            const auto& declaration = layout->desc.bindings[index];
            auto binding = std::find_if(desc.bindings.begin(), desc.bindings.end(), [&](const BindingSetItem& item) {
                return item.type == declaration.type && item.slot == declaration.slot && item.arrayElement == 0;
            });
            if (binding == desc.bindings.end() || !binding->resourceHandle)
            {
                context->error("WebGPU binding set is missing a required resource");
                return nullptr;
            }

            WGPUBindGroupEntry entry = WGPU_BIND_GROUP_ENTRY_INIT;
            entry.binding = layout->nativeBindings[index];
            if (binding->type == ResourceType::Sampler)
            {
                auto* sampler = cast<Sampler>(binding->resourceHandle, context.get());
                if (sampler)
                    entry.sampler = sampler->native.get();
            }
            else if (binding->type == ResourceType::Texture_SRV || binding->type == ResourceType::Texture_UAV)
            {
                auto* texture = cast<Texture>(binding->resourceHandle, context.get());
                const bool storage = binding->type == ResourceType::Texture_UAV;
                if (texture && (storage ? texture->desc.isUAV : texture->desc.isShaderResource) &&
                    resolveComponentMapping(binding->overrideComponentMapping, texture->desc.defaultComponentMapping).isIdentity())
                {
                    auto aspect = WGPUTextureAspect_All;
                    Format format = binding->format;
                    if (!storage && (format == Format::X24G8_UINT || format == Format::X32G8_UINT))
                    {
                        const Format combined = format == Format::X24G8_UINT ? Format::D24S8 : Format::D32S8;
                        if (texture->desc.format != combined)
                        {
                            context->error("WebGPU stencil binding requires a matching depth-stencil texture");
                            return nullptr;
                        }
                        aspect = WGPUTextureAspect_StencilOnly;
                        format = Format::UNKNOWN;
                    }
                    else if (!storage && getFormatInfo(texture->desc.format).hasDepth)
                    {
                        aspect = WGPUTextureAspect_DepthOnly;
                    }

                    auto subresources = binding->subresources;
                    if (storage && subresources.numMipLevels == TextureSubresourceSet::AllMipLevels)
                        subresources.numMipLevels = 1;

                    auto view = texture->createView(format, subresources, binding->dimension, aspect,
                        storage ? WGPUTextureUsage_StorageBinding : WGPUTextureUsage_TextureBinding);
                    if (!view)
                        return nullptr;

                    entry.textureView = view.get();
                    set->views.push_back(std::move(view));
                }
            }
            else
            {
                auto* buffer = cast<Buffer>(binding->resourceHandle, context.get());
                if (buffer)
                {
                    const bool constant = binding->type == ResourceType::ConstantBuffer;
                    const bool writable = binding->type == ResourceType::RawBuffer_UAV || binding->type == ResourceType::StructuredBuffer_UAV;
                    const bool structured = binding->type == ResourceType::StructuredBuffer_SRV || binding->type == ResourceType::StructuredBuffer_UAV;
                    const uint64_t alignment = constant ? context->limits.minUniformBufferOffsetAlignment : context->limits.minStorageBufferOffsetAlignment;
                    const uint64_t maxSize = constant ? context->limits.maxUniformBufferBindingSize : context->limits.maxStorageBufferBindingSize;
                    const auto range = binding->range.resolve(buffer->desc);
                    if (binding->range.byteOffset >= buffer->desc.byteSize ||
                        (binding->range.byteSize != WGPU_WHOLE_SIZE && binding->range.byteSize > buffer->desc.byteSize - binding->range.byteOffset) ||
                        range.byteSize == 0 || range.byteSize % 4 != 0 || range.byteSize > maxSize ||
                        range.byteOffset % alignment != 0 || (writable && !buffer->desc.canHaveUAVs) ||
                        (constant && !buffer->desc.isConstantBuffer) || (structured && buffer->desc.structStride == 0) ||
                        (!constant && !structured && !buffer->desc.canHaveRawViews))
                    {
                        context->error("Unsupported WebGPU buffer binding type, range or offset alignment");
                        return nullptr;
                    }

                    entry.buffer = buffer->native.get();
                    entry.offset = range.byteOffset;
                    entry.size = range.byteSize;
                }
            }

            if (!entry.buffer && !entry.textureView && !entry.sampler)
            {
                context->error("Invalid WebGPU binding set resource, usage or swizzle");
                return nullptr;
            }
            set->resources.emplace_back(binding->resourceHandle);
            set->entries.push_back(entry);
        }
        return set;
    }

    NativeBindGroup BindingSet::materialize(WGPUBindGroupLayout nativeLayout) const
    {
        WGPUBindGroupDescriptor nativeDesc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
        nativeDesc.layout = nativeLayout;
        nativeDesc.entryCount = entries.size();
        nativeDesc.entries = entries.data();
        return context->createChecked<NativeBindGroup>("create bind group", [&] {
            return wgpuDeviceCreateBindGroup(context->device.get(), &nativeDesc);
        });
    }

    bool PipelineBindings::initialize(Context& context, const BindingLayoutVector& layouts)
    {
        if (layouts.size() > context.limits.maxBindGroups)
        {
            context.error("WebGPU pipeline exceeds the native bind group limit");
            return false;
        }

        bool explicitIndices = false;
        for (size_t index = 0; index < layouts.size(); ++index)
        {
            const auto* layout = cast<BindingLayout>(layouts[index].Get(), &context);
            if (!layout)
            {
                context.error("Invalid WebGPU pipeline binding layout");
                return false;
            }
            if (index == 0)
                explicitIndices = layout->desc.registerSpaceIsDescriptorSet;

            uint32_t group = explicitIndices ? layout->desc.registerSpace : uint32_t(index);
            if (explicitIndices != layout->desc.registerSpaceIsDescriptorSet ||
                std::find(groups.begin(), groups.end(), group) != groups.end())
            {
                context.error("WebGPU pipeline binding layouts use inconsistent or duplicate bind group indices");
                return false;
            }
            groups.push_back(group);
        }
        return true;
    }

    ComputePipelineHandle Device::createComputePipeline(const ComputePipelineDesc& desc)
    {
        auto* shader = cast<Shader>(desc.CS.Get(), context.get());
        if (!shader || shader->desc.shaderType != ShaderType::Compute)
        {
            context->error("WebGPU compute pipeline requires a valid compute shader");
            return nullptr;
        }

        auto pipeline = RefCountPtr<ComputePipeline>::Create(new ComputePipeline(context, desc));
        if (!pipeline->bindings.initialize(*context, desc.bindingLayouts))
            return nullptr;

        WGPUComputePipelineDescriptor nativeDesc = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
        nativeDesc.label = nativeString(shader->desc.debugName);
        nativeDesc.compute.module = shader->native.get();
        nativeDesc.compute.entryPoint = nativeString(shader->desc.entryName);
        pipeline->native = context->createChecked<decltype(pipeline->native)>("create compute pipeline",
            [&] { return wgpuDeviceCreateComputePipeline(context->device.get(), &nativeDesc); });
        if (!pipeline->native || !getPipelineBindings(*context, pipeline->bindings, desc.bindingLayouts,
            [&](uint32_t group) { return wgpuComputePipelineGetBindGroupLayout(pipeline->native.get(), group); }))
            return nullptr;

        return pipeline;
    }

    namespace
    {
        WGPUPrimitiveTopology convertTopology(PrimitiveType type)
        {
            switch (type)
            {
            case PrimitiveType::PointList: return WGPUPrimitiveTopology_PointList;
            case PrimitiveType::LineList: return WGPUPrimitiveTopology_LineList;
            case PrimitiveType::LineStrip: return WGPUPrimitiveTopology_LineStrip;
            case PrimitiveType::TriangleList: return WGPUPrimitiveTopology_TriangleList;
            case PrimitiveType::TriangleStrip: return WGPUPrimitiveTopology_TriangleStrip;
            default: return WGPUPrimitiveTopology_Undefined;
            }
        }

        WGPUCullMode convertCull(RasterCullMode cull)
        {
            switch (cull)
            {
            case RasterCullMode::Front: return WGPUCullMode_Front;
            case RasterCullMode::Back: return WGPUCullMode_Back;
            case RasterCullMode::None: return WGPUCullMode_None;
            default: return WGPUCullMode_Undefined;
            }
        }

        WGPUBlendFactor convertBlendFactor(BlendFactor factor)
        {
            switch (factor)
            {
            case BlendFactor::Zero: return WGPUBlendFactor_Zero;
            case BlendFactor::One: return WGPUBlendFactor_One;
            case BlendFactor::SrcColor: return WGPUBlendFactor_Src;
            case BlendFactor::InvSrcColor: return WGPUBlendFactor_OneMinusSrc;
            case BlendFactor::SrcAlpha: return WGPUBlendFactor_SrcAlpha;
            case BlendFactor::InvSrcAlpha: return WGPUBlendFactor_OneMinusSrcAlpha;
            case BlendFactor::DstColor: return WGPUBlendFactor_Dst;
            case BlendFactor::InvDstColor: return WGPUBlendFactor_OneMinusDst;
            case BlendFactor::DstAlpha: return WGPUBlendFactor_DstAlpha;
            case BlendFactor::InvDstAlpha: return WGPUBlendFactor_OneMinusDstAlpha;
            case BlendFactor::SrcAlphaSaturate: return WGPUBlendFactor_SrcAlphaSaturated;
            case BlendFactor::ConstantColor: return WGPUBlendFactor_Constant;
            case BlendFactor::InvConstantColor: return WGPUBlendFactor_OneMinusConstant;
            case BlendFactor::Src1Color: return WGPUBlendFactor_Src1;
            case BlendFactor::InvSrc1Color: return WGPUBlendFactor_OneMinusSrc1;
            case BlendFactor::Src1Alpha: return WGPUBlendFactor_Src1Alpha;
            case BlendFactor::InvSrc1Alpha: return WGPUBlendFactor_OneMinusSrc1Alpha;
            default: return WGPUBlendFactor_Undefined;
            }
        }

        WGPUBlendOperation convertBlendOperation(BlendOp op)
        {
            switch (op)
            {
            case BlendOp::Add: return WGPUBlendOperation_Add;
            case BlendOp::Subtract: return WGPUBlendOperation_Subtract;
            case BlendOp::ReverseSubtract: return WGPUBlendOperation_ReverseSubtract;
            case BlendOp::Min: return WGPUBlendOperation_Min;
            case BlendOp::Max: return WGPUBlendOperation_Max;
            default: return WGPUBlendOperation_Undefined;
            }
        }

        WGPUBlendComponent blendComponent(BlendOp op, BlendFactor source, BlendFactor dest)
        {
            WGPUBlendComponent result = WGPU_BLEND_COMPONENT_INIT;
            result.operation = convertBlendOperation(op);
            result.srcFactor = convertBlendFactor(source);
            result.dstFactor = convertBlendFactor(dest);
            return result;
        }

        WGPUStencilOperation convertStencil(StencilOp op)
        {
            switch (op)
            {
            case StencilOp::Keep: return WGPUStencilOperation_Keep;
            case StencilOp::Zero: return WGPUStencilOperation_Zero;
            case StencilOp::Replace: return WGPUStencilOperation_Replace;
            case StencilOp::IncrementAndClamp: return WGPUStencilOperation_IncrementClamp;
            case StencilOp::DecrementAndClamp: return WGPUStencilOperation_DecrementClamp;
            case StencilOp::Invert: return WGPUStencilOperation_Invert;
            case StencilOp::IncrementAndWrap: return WGPUStencilOperation_IncrementWrap;
            case StencilOp::DecrementAndWrap: return WGPUStencilOperation_DecrementWrap;
            default: return WGPUStencilOperation_Undefined;
            }
        }

        WGPUStencilFaceState stencilFace(const DepthStencilState::StencilOpDesc& face)
        {
            WGPUStencilFaceState result = WGPU_STENCIL_FACE_STATE_INIT;
            result.compare = convertCompare(face.stencilFunc);
            result.failOp = convertStencil(face.failOp);
            result.depthFailOp = convertStencil(face.depthFailOp);
            result.passOp = convertStencil(face.passOp);
            return result;
        }
    }

    FramebufferHandle Device::createFramebuffer(const FramebufferDesc& desc)
    {
        if (const char* error = validateFramebufferLoadStoreOps(desc))
        {
            context->error(error);
            return nullptr;
        }

        const auto sameTexture = [&](ITexture* first, ITexture* second) {
            const auto* lhs = cast<Texture>(first, context.get());
            const auto* rhs = cast<Texture>(second, context.get());
            return lhs && rhs && lhs->native.get() == rhs->native.get();
        };
        if (const char* error = validateFramebufferColorResolves(desc, sameTexture))
        {
            context->error(error);
            return nullptr;
        }

        if ((desc.colorAttachments.empty() && !desc.depthAttachment.valid()) || desc.shadingRateAttachment.valid() ||
            desc.colorAttachments.size() > context->limits.maxColorAttachments)
        {
            context->error("Unsupported WebGPU framebuffer attachment list");
            return nullptr;
        }

        auto framebuffer = RefCountPtr<Framebuffer>::Create(new Framebuffer);
        framebuffer->context = context;
        framebuffer->desc = desc;
        framebuffer->hasAttachmentOps = hasFramebufferLoadStoreOps(desc) || hasFramebufferColorResolves(desc);
        auto createAttachmentView = [&](const FramebufferAttachment& attachment, bool depth) -> NativeView {
            auto* texture = cast<Texture>(attachment.texture, context.get());
            auto range = attachment.subresources;
            if (texture && attachment.resolveTexture)
                range = framebufferResolveRange(range, texture->desc);
            if (!texture || !texture->desc.isRenderTarget ||
                textureDimension(texture->desc.dimension) != WGPUTextureDimension_2D ||
                range.baseMipLevel >= texture->desc.mipLevels || range.baseArraySlice >= texture->desc.arraySize ||
                range.numMipLevels == 0 || range.numArraySlices != 1 || (!depth && attachment.isReadOnly) ||
                getFormatInfo(texture->desc.format).hasDepth != depth)
            {
                context->error("Unsupported WebGPU framebuffer attachment");
                return {};
            }

            range.numMipLevels = 1;
            TextureSlice slice = TextureSlice().setMipLevel(range.baseMipLevel).resolve(texture->desc);
            auto& info = framebuffer->info;
            if (info.width && (info.width != slice.width || info.height != slice.height || info.sampleCount != texture->desc.sampleCount))
            {
                context->error("WebGPU framebuffer attachment extents and sample counts must match");
                return {};
            }
            info.width = slice.width;
            info.height = slice.height;
            info.sampleCount = texture->desc.sampleCount;
            framebuffer->textures.emplace_back(texture);
            const auto viewDimension = texture->desc.sampleCount > 1 ? TextureDimension::Texture2DMS : TextureDimension::Texture2D;
            return texture->createView(attachment.format, range, viewDimension, WGPUTextureAspect_All,
                WGPUTextureUsage_RenderAttachment);
        };

        for (const auto& attachment : desc.colorAttachments)
        {
            auto view = createAttachmentView(attachment, false);
            if (!view)
                return nullptr;
            const auto format = attachment.format == Format::UNKNOWN ? attachment.texture->getDesc().format : attachment.format;
            framebuffer->colorViews.push_back(std::move(view));
            framebuffer->info.colorFormats.push_back(format);

            auto& resolveView = framebuffer->resolveViews.emplace_back();
            if (attachment.resolveTexture)
            {
                auto* source = cast<Texture>(attachment.texture, context.get());
                auto* target = cast<Texture>(attachment.resolveTexture, context.get());
                if (!target || convertFormat(source->desc.format) != convertFormat(target->desc.format) ||
                    !supportsColorResolve(*context, convertFormat(format)))
                {
                    context->error("Unsupported WebGPU framebuffer color resolve texture or format");
                    return nullptr;
                }

                const auto range = framebufferResolveRange(attachment.resolveSubresources, target->desc);
                resolveView = target->createView(Format::UNKNOWN, range, TextureDimension::Texture2D,
                    WGPUTextureAspect_All, WGPUTextureUsage_RenderAttachment);
                if (!resolveView)
                    return nullptr;
                framebuffer->textures.emplace_back(target);
            }
        }
        if (desc.depthAttachment.valid())
        {
            framebuffer->depthView = createAttachmentView(desc.depthAttachment, true);
            if (!framebuffer->depthView)
                return nullptr;
            framebuffer->info.depthFormat = desc.depthAttachment.format == Format::UNKNOWN
                ? desc.depthAttachment.texture->getDesc().format : desc.depthAttachment.format;
        }
        return framebuffer;
    }

    GraphicsPipelineHandle Device::createGraphicsPipeline(const GraphicsPipelineDesc& desc, IFramebuffer* resource)
    {
        auto* framebuffer = cast<Framebuffer>(resource, context.get());
        if (!framebuffer)
        {
            context->error("Invalid WebGPU framebuffer for graphics pipeline");
            return nullptr;
        }
        return createGraphicsPipeline(desc, framebuffer->info);
    }

    GraphicsPipelineHandle Device::createGraphicsPipeline(const GraphicsPipelineDesc& desc, const FramebufferInfo& framebuffer)
    {
        auto* vertex = cast<Shader>(desc.VS.Get(), context.get());
        auto* fragment = cast<Shader>(desc.PS.Get(), context.get());
        auto* input = cast<InputLayout>(desc.inputLayout.Get(), context.get());
        auto topology = convertTopology(desc.primType);
        const auto& raster = desc.renderState.rasterState;
        const auto& depth = desc.renderState.depthStencilState;
        if (!vertex || vertex->desc.shaderType != ShaderType::Vertex ||
            (desc.PS && (!fragment || fragment->desc.shaderType != ShaderType::Pixel)) ||
            (!fragment && !framebuffer.colorFormats.empty()) || (desc.inputLayout && !input) ||
            desc.HS || desc.DS || desc.GS || desc.shadingRateState.enabled || desc.renderState.singlePassStereo.enabled ||
            topology == WGPUPrimitiveTopology_Undefined || raster.forcedSampleCount ||
            raster.programmableSamplePositionsEnable || raster.antialiasedLineEnable || raster.quadFillEnable ||
            framebuffer.sampleQuality != 0 || (framebuffer.sampleCount != 1 && framebuffer.sampleCount != 4) ||
            (framebuffer.colorFormats.empty() && framebuffer.depthFormat == Format::UNKNOWN))
        {
            context->error("Unsupported WebGPU graphics pipeline descriptor");
            return nullptr;
        }

        const bool wireframe = raster.fillMode == RasterFillMode::Wireframe;
        if ((wireframe && !context->hasFeature(WGPUFeatureName(WGPUNativeFeature_PolygonModeLine))) ||
            (raster.conservativeRasterEnable &&
                (wireframe || !context->hasFeature(WGPUFeatureName(WGPUNativeFeature_ConservativeRasterization)))))
        {
            context->error("Requested WebGPU raster mode is unavailable on the device");
            return nullptr;
        }

        auto pipeline = RefCountPtr<GraphicsPipeline>::Create(new GraphicsPipeline(context, desc));
        pipeline->framebufferInfo = framebuffer;
        if (!pipeline->bindings.initialize(*context, desc.bindingLayouts))
            return nullptr;

        WGPURenderPipelineDescriptor nativeDesc = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
        nativeDesc.label = nativeString(vertex->desc.debugName);
        nativeDesc.vertex.module = vertex->native.get();
        nativeDesc.vertex.entryPoint = nativeString(vertex->desc.entryName);
        if (input)
        {
            nativeDesc.vertex.bufferCount = input->buffers.size();
            nativeDesc.vertex.buffers = input->buffers.data();
        }
        nativeDesc.primitive.topology = topology;
        nativeDesc.primitive.frontFace = raster.frontCounterClockwise ? WGPUFrontFace_CCW : WGPUFrontFace_CW;
        nativeDesc.primitive.cullMode = convertCull(raster.cullMode);
        nativeDesc.primitive.unclippedDepth = !raster.depthClipEnable && context->hasFeature(WGPUFeatureName_DepthClipControl);

        WGPUPrimitiveStateExtras primitiveExtras{};
        if (wireframe || raster.conservativeRasterEnable)
        {
            primitiveExtras.chain.sType = WGPUSType(WGPUSType_PrimitiveStateExtras);
            primitiveExtras.polygonMode = wireframe ? WGPUPolygonMode_Line : WGPUPolygonMode_Fill;
            primitiveExtras.conservative = raster.conservativeRasterEnable;
            nativeDesc.primitive.nextInChain = &primitiveExtras.chain;
        }

        WGPUDepthStencilState depthStencil = WGPU_DEPTH_STENCIL_STATE_INIT;
        if (framebuffer.depthFormat != Format::UNKNOWN)
        {
            depthStencil.format = convertFormat(framebuffer.depthFormat);
            if (!(queryFormatSupport(framebuffer.depthFormat) & FormatSupport::DepthStencil) ||
                (depth.stencilEnable && !getFormatInfo(framebuffer.depthFormat).hasStencil))
            {
                context->error("Unsupported WebGPU pipeline depth-stencil format");
                return nullptr;
            }
            depthStencil.depthWriteEnabled = depth.depthTestEnable && depth.depthWriteEnable
                ? WGPUOptionalBool_True : WGPUOptionalBool_False;
            depthStencil.depthCompare = depth.depthTestEnable ? convertCompare(depth.depthFunc) : WGPUCompareFunction_Always;
            if (depth.stencilEnable)
            {
                depthStencil.stencilFront = stencilFace(depth.frontFaceStencil);
                depthStencil.stencilBack = stencilFace(depth.backFaceStencil);
                depthStencil.stencilReadMask = depth.stencilReadMask;
                depthStencil.stencilWriteMask = depth.stencilWriteMask;
            }
            else
            {
                depthStencil.stencilWriteMask = 0;
            }
            depthStencil.depthBias = raster.depthBias;
            depthStencil.depthBiasSlopeScale = raster.slopeScaledDepthBias;
            depthStencil.depthBiasClamp = raster.depthBiasClamp;
            nativeDesc.depthStencil = &depthStencil;
        }

        WGPUFragmentState fragmentState = WGPU_FRAGMENT_STATE_INIT;
        WGPUColorTargetState targets[c_MaxRenderTargets];
        WGPUBlendState blends[c_MaxRenderTargets]{};
        if (fragment)
        {
            fragmentState.module = fragment->native.get();
            fragmentState.entryPoint = nativeString(fragment->desc.entryName);
            fragmentState.targetCount = framebuffer.colorFormats.size();
            fragmentState.targets = targets;
            nativeDesc.fragment = &fragmentState;
            for (size_t i = 0; i < framebuffer.colorFormats.size(); ++i)
            {
                Format format = framebuffer.colorFormats[i];
                auto support = queryFormatSupport(format);
                const auto& blend = desc.renderState.blendState.targets[i];
                if (!(support & FormatSupport::RenderTarget) || (blend.blendEnable && !(support & FormatSupport::Blendable)) ||
                    (WGPUColorWriteMask(blend.colorWriteMask) & ~WGPUColorWriteMask_All))
                {
                    context->error("Unsupported WebGPU graphics pipeline color format or blending");
                    return nullptr;
                }

                targets[i] = WGPU_COLOR_TARGET_STATE_INIT;
                targets[i].format = convertFormat(format);
                targets[i].writeMask = WGPUColorWriteMask(blend.colorWriteMask);
                if (blend.blendEnable)
                {
                    blends[i].color = blendComponent(blend.blendOp, blend.srcBlend, blend.destBlend);
                    blends[i].alpha = blendComponent(blend.blendOpAlpha, blend.srcBlendAlpha, blend.destBlendAlpha);
                    targets[i].blend = &blends[i];
                }
            }
        }
        nativeDesc.multisample.count = framebuffer.sampleCount;
        nativeDesc.multisample.alphaToCoverageEnabled = desc.renderState.blendState.alphaToCoverageEnable;

        auto createNative = [&](WGPUIndexFormat indexFormat, auto& native, PipelineBindings& bindings) {
            nativeDesc.primitive.stripIndexFormat = indexFormat;
            native = context->createChecked<decltype(pipeline->native)>("create render pipeline",
                [&] { return wgpuDeviceCreateRenderPipeline(context->device.get(), &nativeDesc); });
            return native && getPipelineBindings(*context, bindings, desc.bindingLayouts,
                [&](uint32_t group) { return wgpuRenderPipelineGetBindGroupLayout(native.get(), group); });
        };
        if (!createNative(WGPUIndexFormat_Undefined, pipeline->native, pipeline->bindings))
            return nullptr;

        if (topology == WGPUPrimitiveTopology_TriangleStrip || topology == WGPUPrimitiveTopology_LineStrip)
        {
            pipeline->strip16Bindings.groups = pipeline->bindings.groups;
            pipeline->strip32Bindings.groups = pipeline->bindings.groups;
            if (!createNative(WGPUIndexFormat_Uint16, pipeline->strip16, pipeline->strip16Bindings) ||
                !createNative(WGPUIndexFormat_Uint32, pipeline->strip32, pipeline->strip32Bindings))
                return nullptr;
        }
        return pipeline;
    }
}
