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
#include <nvrhi/common/containers.h>
#include <nvrhi/common/misc.h>
#include <nvrhi/utils.h>

#include <algorithm>


namespace nvrhi::d3d11
{
static uint32_t nativeSlotCount(ResourceType type, D3D_FEATURE_LEVEL featureLevel)
{
    switch (type)
    {
    case ResourceType::Texture_SRV:
    case ResourceType::TypedBuffer_SRV:
    case ResourceType::StructuredBuffer_SRV:
    case ResourceType::RawBuffer_SRV:
        return D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT;
    case ResourceType::Texture_UAV:
    case ResourceType::TypedBuffer_UAV:
    case ResourceType::StructuredBuffer_UAV:
    case ResourceType::RawBuffer_UAV:
        if (featureLevel >= D3D_FEATURE_LEVEL_11_1)
            return D3D11_1_UAV_SLOT_COUNT;
        if (featureLevel == D3D_FEATURE_LEVEL_11_0)
            return D3D11_PS_CS_UAV_REGISTER_COUNT;
        return 1;
    case ResourceType::ConstantBuffer:
    case ResourceType::VolatileConstantBuffer:
    case ResourceType::PushConstants:
        return D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT;
    case ResourceType::Sampler:
        return D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT;
    default:
        return 0;
    }
}

BindingLayoutHandle Device::createBindingLayout(const BindingLayoutDesc& desc)
{
    for (const auto& item : desc.bindings)
    {
        const uint32_t limit = nativeSlotCount(item.type, m_Context.device->GetFeatureLevel());
        if (item.slot >= limit || item.getArraySize() == 0 || item.getArraySize() > limit - item.slot)
        {
            m_Context.error("D3D11 binding layout uses an unsupported type or exceeds its native slot limit.");
            return nullptr;
        }
    }
    BindingLayout* layout = new BindingLayout();
    layout->desc = desc;
    return BindingLayoutHandle::Create(layout);
}

BindingLayoutHandle Device::createBindlessLayout(const BindlessLayoutDesc&)
{
    return nullptr;
}

BindingSetHandle Device::createBindingSet(const BindingSetDesc& desc, IBindingLayout* layout)
{
    if (!layout || !layout->getDesc())
        return nullptr;

    auto ret = RefCountPtr<BindingSet>::Create(new BindingSet());
    ret->desc = desc;
    ret->layout = layout;
    ret->visibility = layout->getDesc()->visibility;

    // See https://learn.microsoft.com/en-us/windows/win32/api/d3d11_1/nf-d3d11_1-id3d11devicecontext1-vssetconstantbuffers1
    const uint32_t sizeOfConstantInBytes = 16u;

    for (const BindingSetItem& binding : desc.bindings)
    {
        const uint32_t limit = nativeSlotCount(binding.type, m_Context.device->GetFeatureLevel());
        if (binding.type == ResourceType::None)
            continue;
        if (binding.slot >= limit || binding.arrayElement >= limit - binding.slot)
        {
            m_Context.error("D3D11 binding set uses an unsupported type or exceeds its native slot limit.");
            return nullptr;
        }
        uint32_t slot = binding.slot + binding.arrayElement;

        if (!binding.resourceHandle)
        {
            if (binding.type == ResourceType::TypedBuffer_SRV || binding.type == ResourceType::TypedBuffer_UAV)
                continue;
            if (binding.type != ResourceType::PushConstants)
            {
                m_Context.error("D3D11 binding requires a resource.");
                return nullptr;
            }
        }

        switch (binding.type)  // NOLINT(clang-diagnostic-switch-enum)
        {
        case ResourceType::Texture_SRV:
        {
            const auto texture = checked_cast<Texture*>(binding.resourceHandle);

            // D3D11_SHADER_RESOURCE_VIEW_DESC has no component-mapping field.
            if (!resolveComponentMapping(binding.overrideComponentMapping, texture->desc.defaultComponentMapping).isIdentity())
            {
                m_Context.error("D3D11 does not support shader resource view component swizzles.");
                return nullptr;
            }

            assert(ret->SRVs[slot] == nullptr);
            ret->SRVs[slot] = texture->getSRV(binding.format, binding.subresources, binding.dimension);
            if (!ret->SRVs[slot])
                return nullptr;

            ret->minSRVSlot = std::min(ret->minSRVSlot, slot);
            ret->maxSRVSlot = std::max(ret->maxSRVSlot, slot);
        }

        break;

        case ResourceType::Texture_UAV:
        {
            const auto texture = checked_cast<Texture*>(binding.resourceHandle);

            ret->UAVs[slot] = texture->getUAV(binding.format, binding.subresources, binding.dimension);
            if (!ret->UAVs[slot])
                return nullptr;

            ret->minUAVSlot = std::min(ret->minUAVSlot, slot);
            ret->maxUAVSlot = std::max(ret->maxUAVSlot, slot);
        }

        break;

        case ResourceType::TypedBuffer_SRV:
        case ResourceType::StructuredBuffer_SRV:
        case ResourceType::RawBuffer_SRV:
        {
            const auto buffer = checked_cast<Buffer*>(binding.resourceHandle);

            assert(ret->SRVs[slot] == nullptr);
            ret->SRVs[slot] = buffer->getSRV(binding.format, binding.range, binding.type);
            if (!ret->SRVs[slot])
                return nullptr;

            ret->minSRVSlot = std::min(ret->minSRVSlot, slot);
            ret->maxSRVSlot = std::max(ret->maxSRVSlot, slot);
        }

        break;

        case ResourceType::TypedBuffer_UAV:
        case ResourceType::StructuredBuffer_UAV:
        case ResourceType::RawBuffer_UAV:
        {
            const auto buffer = checked_cast<Buffer*>(binding.resourceHandle);
            ret->UAVs[slot] = buffer->getUAV(binding.format, binding.range, binding.type);
            if (!ret->UAVs[slot])
                return nullptr;

            ret->minUAVSlot = std::min(ret->minUAVSlot, slot);
            ret->maxUAVSlot = std::max(ret->maxUAVSlot, slot);
        }

        break;

        // DX11 makes no distinction between regular and volatile CBs
        case ResourceType::ConstantBuffer:
        case ResourceType::VolatileConstantBuffer:
        {
            assert(ret->constantBuffers[slot] == nullptr);

            const auto buffer = checked_cast<Buffer*>(binding.resourceHandle);
            const BufferRange range = binding.range.resolve(buffer->desc);
            if (!binding.range.isEntireBuffer(buffer->desc) &&
                (!m_Context.constantBufferRanges || range.byteOffset % c_ConstantBufferOffsetSizeAlignment != 0 ||
                    range.byteSize == 0 || range.byteSize > D3D11_REQ_CONSTANT_BUFFER_ELEMENT_COUNT * sizeOfConstantInBytes))
            {
                m_Context.error("D3D11 constant buffer range is unsupported, misaligned or too large.");
                return nullptr;
            }

            ret->constantBuffers[slot] = buffer->resource.Get();

            // Calculate the offset and size of the CB range, in 16-byte constants.
            ret->constantBufferOffsets[slot] = (UINT)range.byteOffset / sizeOfConstantInBytes;
            ret->constantBufferCounts[slot] = align(UINT(std::min<uint64_t>(range.byteSize,
                D3D11_REQ_CONSTANT_BUFFER_ELEMENT_COUNT * sizeOfConstantInBytes)), c_ConstantBufferOffsetSizeAlignment) / sizeOfConstantInBytes;

            ret->minConstantBufferSlot = std::min(ret->minConstantBufferSlot, slot);
            ret->maxConstantBufferSlot = std::max(ret->maxConstantBufferSlot, slot);
        }

        break;

        case ResourceType::Sampler:
        {
            assert(ret->samplers[slot] == nullptr);

            const auto sampler = checked_cast<Sampler*>(binding.resourceHandle);
            ret->samplers[slot] = sampler->sampler.Get();

            ret->minSamplerSlot = std::min(ret->minSamplerSlot, slot);
            ret->maxSamplerSlot = std::max(ret->maxSamplerSlot, slot);
        }

        break;

        case ResourceType::PushConstants:
        {
            ret->constantBuffers[slot] = m_Context.pushConstantBuffer;
            // Set the offset and size of the CB range, in 16-byte constants, same as for constant buffers.
            ret->constantBufferOffsets[slot] = 0;
            ret->constantBufferCounts[slot] = align(c_MaxPushConstantSize, c_ConstantBufferOffsetSizeAlignment) / sizeOfConstantInBytes;

            ret->minConstantBufferSlot = std::min(ret->minConstantBufferSlot, slot);
            ret->maxConstantBufferSlot = std::max(ret->maxConstantBufferSlot, slot);
        }

        break;

        default: {
            const std::string message = std::string("Unsupported resource binding type: ") + utils::ResourceTypeToString(binding.type);
            m_Context.error(message);
            continue;
        }
        }

        if (binding.resourceHandle)
        {
            ret->resources.push_back(binding.resourceHandle);
        }
    }

    return ret;
}

DescriptorTableHandle Device::createDescriptorTable(IBindingLayout*)
{
    return nullptr;
}

void Device::resizeDescriptorTable(IDescriptorTable*, uint32_t, bool)
{
    utils::NotSupported();
}

bool Device::writeDescriptorTable(IDescriptorTable*, const BindingSetItem&)
{
    utils::NotSupported();
    return false;
}

template<typename T, typename Bind>
static void bindOccupiedSlots(uint32_t first, uint32_t last, const T* slots, Bind bind)
{
    uint32_t slot = first;
    while (slot <= last)
    {
        if (!slots[slot])
        {
            ++slot;
            continue;
        }
        const uint32_t start = slot++;
        while (slot <= last && slots[slot])
            ++slot;
        bind(start, slot - start);
    }
}

#define D3D11_SET_ARRAY(method, min, max, array) \
    bindOccupiedSlots(min, max, array, [&](uint32_t slot, uint32_t count) \
        { m_RecordingContext->method(slot, count, &(array)[slot]); })
#define D3D11_SET_ARRAY1(method, min, max, array, offsets, counts) \
    bindOccupiedSlots(min, max, array, [&](uint32_t slot, uint32_t count) \
        { m_RecordingContext1->method(slot, count, &(array)[slot], &(offsets)[slot], &(counts)[slot]); })

void CommandList::bindGraphicsResourceSets(
    const BindingSetVector& setsToBind,
    const IGraphicsPipeline* newPipeline) const
{
    for(IBindingSet* _set : setsToBind)
    {
        if (!_set)
            continue;

        BindingSet* set = checked_cast<BindingSet*>(_set);
        const GraphicsPipeline* pipeline = checked_cast<const GraphicsPipeline*>(newPipeline);

        ShaderType stagesToBind = set->visibility & pipeline->shaderMask;

        if ((stagesToBind & ShaderType::Vertex) != 0)
        {
            if (m_RecordingContext1 && m_Context.constantBufferRanges)
            {
                D3D11_SET_ARRAY1(VSSetConstantBuffers1, set->minConstantBufferSlot, set->maxConstantBufferSlot, set->constantBuffers, set->constantBufferOffsets, set->constantBufferCounts);
            }
            else
            {
                D3D11_SET_ARRAY(VSSetConstantBuffers, set->minConstantBufferSlot, set->maxConstantBufferSlot, set->constantBuffers);
            }
            D3D11_SET_ARRAY(VSSetShaderResources, set->minSRVSlot, set->maxSRVSlot, set->SRVs);
            D3D11_SET_ARRAY(VSSetSamplers, set->minSamplerSlot, set->maxSamplerSlot, set->samplers);
        }

        if ((stagesToBind & ShaderType::Hull) != 0)
        {
            if (m_RecordingContext1 && m_Context.constantBufferRanges)
            {
                D3D11_SET_ARRAY1(HSSetConstantBuffers1, set->minConstantBufferSlot, set->maxConstantBufferSlot, set->constantBuffers, set->constantBufferOffsets, set->constantBufferCounts);
            }
            else
            {
                D3D11_SET_ARRAY(HSSetConstantBuffers, set->minConstantBufferSlot, set->maxConstantBufferSlot, set->constantBuffers);
            }
            D3D11_SET_ARRAY(HSSetShaderResources, set->minSRVSlot, set->maxSRVSlot, set->SRVs);
            D3D11_SET_ARRAY(HSSetSamplers, set->minSamplerSlot, set->maxSamplerSlot, set->samplers);
        }

        if ((stagesToBind & ShaderType::Domain) != 0)
        {
            if (m_RecordingContext1 && m_Context.constantBufferRanges)
            {
                D3D11_SET_ARRAY1(DSSetConstantBuffers1, set->minConstantBufferSlot, set->maxConstantBufferSlot, set->constantBuffers, set->constantBufferOffsets, set->constantBufferCounts);
            }
            else
            {
                D3D11_SET_ARRAY(DSSetConstantBuffers, set->minConstantBufferSlot, set->maxConstantBufferSlot, set->constantBuffers);
            }
            D3D11_SET_ARRAY(DSSetShaderResources, set->minSRVSlot, set->maxSRVSlot, set->SRVs);
            D3D11_SET_ARRAY(DSSetSamplers, set->minSamplerSlot, set->maxSamplerSlot, set->samplers);
        }

        if ((stagesToBind & ShaderType::Geometry) != 0)
        {
            if (m_RecordingContext1 && m_Context.constantBufferRanges)
            {
                D3D11_SET_ARRAY1(GSSetConstantBuffers1, set->minConstantBufferSlot, set->maxConstantBufferSlot, set->constantBuffers, set->constantBufferOffsets, set->constantBufferCounts);
            }
            else
            {
                D3D11_SET_ARRAY(GSSetConstantBuffers, set->minConstantBufferSlot, set->maxConstantBufferSlot, set->constantBuffers);
            }
            D3D11_SET_ARRAY(GSSetShaderResources, set->minSRVSlot, set->maxSRVSlot, set->SRVs);
            D3D11_SET_ARRAY(GSSetSamplers, set->minSamplerSlot, set->maxSamplerSlot, set->samplers);
        }

        if ((stagesToBind & ShaderType::Pixel) != 0)
        {
            if (m_RecordingContext1 && m_Context.constantBufferRanges)
            {
                D3D11_SET_ARRAY1(PSSetConstantBuffers1, set->minConstantBufferSlot, set->maxConstantBufferSlot, set->constantBuffers, set->constantBufferOffsets, set->constantBufferCounts);
            }
            else
            {
                D3D11_SET_ARRAY(PSSetConstantBuffers, set->minConstantBufferSlot, set->maxConstantBufferSlot, set->constantBuffers);
            }
            D3D11_SET_ARRAY(PSSetShaderResources, set->minSRVSlot, set->maxSRVSlot, set->SRVs);
            D3D11_SET_ARRAY(PSSetSamplers, set->minSamplerSlot, set->maxSamplerSlot, set->samplers);
        }
    }
}

void CommandList::bindComputeResourceSets(const BindingSetVector& resourceSets) const
{
    for(IBindingSet* _set : resourceSets)
    {
        if (!_set)
            continue;
        BindingSet* set = checked_cast<BindingSet*>(_set);

        if ((set->visibility & ShaderType::Compute) == 0)
            continue;

        if (m_RecordingContext1 && m_Context.constantBufferRanges)
        {
            D3D11_SET_ARRAY1(CSSetConstantBuffers1, set->minConstantBufferSlot, set->maxConstantBufferSlot, set->constantBuffers, set->constantBufferOffsets, set->constantBufferCounts);
        }
        else
        {
            D3D11_SET_ARRAY(CSSetConstantBuffers, set->minConstantBufferSlot, set->maxConstantBufferSlot, set->constantBuffers);
        }
        D3D11_SET_ARRAY(CSSetShaderResources, set->minSRVSlot, set->maxSRVSlot, set->SRVs);
        D3D11_SET_ARRAY(CSSetSamplers, set->minSamplerSlot, set->maxSamplerSlot, set->samplers);

        bindOccupiedSlots(set->minUAVSlot, set->maxUAVSlot, set->UAVs, [&](uint32_t slot, uint32_t count)
        {
            m_RecordingContext->CSSetUnorderedAccessViews(slot, count, &set->UAVs[slot], nullptr);
        });
    }
}

#undef D3D11_SET_ARRAY
#undef D3D11_SET_ARRAY1

} // namespace nvrhi::d3d11
