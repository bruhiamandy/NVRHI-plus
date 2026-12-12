#pragma once

#include <nvrhi/nvrhi.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace nvrhi
{
    inline bool hasAttachmentLoadStoreOps(const FramebufferAttachment& attachment)
    {
        return attachment.loadOp != AttachmentLoadOp::Load || attachment.storeOp != AttachmentStoreOp::Store;
    }

    inline bool hasFramebufferLoadStoreOps(const FramebufferDesc& desc)
    {
        return hasAttachmentLoadStoreOps(desc.depthAttachment) || hasAttachmentLoadStoreOps(desc.shadingRateAttachment) ||
            std::any_of(desc.colorAttachments.begin(), desc.colorAttachments.end(), hasAttachmentLoadStoreOps);
    }

    inline bool hasFramebufferColorResolves(const FramebufferDesc& desc)
    {
        return desc.depthAttachment.resolveTexture || desc.shadingRateAttachment.resolveTexture ||
            std::any_of(desc.colorAttachments.begin(), desc.colorAttachments.end(),
                [](const FramebufferAttachment& attachment) { return attachment.resolveTexture != nullptr; });
    }

    inline TextureSubresourceSet framebufferResolveRange(TextureSubresourceSet range, const TextureDesc& desc)
    {
        if (range.numMipLevels == TextureSubresourceSet::AllMipLevels && range.baseMipLevel < desc.mipLevels)
            range.numMipLevels = desc.mipLevels - range.baseMipLevel;
        if (range.numArraySlices == TextureSubresourceSet::AllArraySlices && range.baseArraySlice < desc.arraySize)
            range.numArraySlices = desc.arraySize - range.baseArraySlice;
        return range;
    }

    template<typename SameTexture>
    const char* validateFramebufferColorResolves(const FramebufferDesc& desc, SameTexture sameTexture)
    {
        if (desc.depthAttachment.resolveTexture || desc.shadingRateAttachment.resolveTexture)
            return "Framebuffer resolve destinations are only supported on color attachments";

        const auto validRange = [](const TextureSubresourceSet& range, const TextureDesc& texture) {
            return range.baseMipLevel < texture.mipLevels && range.numMipLevels == 1 &&
                range.baseArraySlice < texture.arraySize && range.numArraySlices != 0 &&
                range.numArraySlices <= texture.arraySize - range.baseArraySlice;
        };

        for (size_t i = 0; i < desc.colorAttachments.size(); ++i)
        {
            const auto& attachment = desc.colorAttachments[i];
            if (!attachment.resolveTexture)
                continue;
            if (!attachment.texture || attachment.isReadOnly || sameTexture(attachment.texture, attachment.resolveTexture))
                return "Framebuffer color resolves require separate writable source and destination textures";

            const auto& source = attachment.texture->getDesc();
            const auto& dest = attachment.resolveTexture->getDesc();
            if (dest.isTransientAttachment)
                return "Framebuffer color resolve destinations must be persistent textures";
            const auto format = attachment.format == Format::UNKNOWN ? source.format : attachment.format;
            if (!source.isRenderTarget || !dest.isRenderTarget || source.sampleCount <= 1 || dest.sampleCount != 1)
                return "Framebuffer color resolves require a multisample render target and a single-sample render target";

            if ((source.dimension != TextureDimension::Texture2DMS && source.dimension != TextureDimension::Texture2DMSArray) ||
                (dest.dimension != TextureDimension::Texture2D && dest.dimension != TextureDimension::Texture2DArray &&
                    dest.dimension != TextureDimension::TextureCube && dest.dimension != TextureDimension::TextureCubeArray))
                return "Framebuffer color resolves require 2D textures";

            if (format == Format::UNKNOWN || format >= Format::COUNT || format != dest.format)
                return "Framebuffer color resolve source and destination views must have matching formats";
            const auto& formatInfo = getFormatInfo(format);
            if (formatInfo.kind == FormatKind::Integer || formatInfo.kind == FormatKind::DepthStencil || formatInfo.blockSize != 1)
                return "Framebuffer color resolves require a non-integer uncompressed color format";

            const auto sourceRange = framebufferResolveRange(attachment.subresources, source);
            const auto destRange = framebufferResolveRange(attachment.resolveSubresources, dest);
            if (!validRange(sourceRange, source) || !validRange(destRange, dest) ||
                sourceRange.numArraySlices != destRange.numArraySlices)
                return "Framebuffer color resolve views must select one mip and matching layer counts";

            const auto sourceSlice = TextureSlice().setMipLevel(sourceRange.baseMipLevel).resolve(source);
            const auto destSlice = TextureSlice().setMipLevel(destRange.baseMipLevel).resolve(dest);
            if (sourceSlice.width != destSlice.width || sourceSlice.height != destSlice.height)
                return "Framebuffer color resolve views must have matching extents";

            for (size_t j = 0; j < i; ++j)
            {
                const auto& previous = desc.colorAttachments[j];
                if (!previous.resolveTexture || !sameTexture(previous.resolveTexture, attachment.resolveTexture))
                    continue;

                const auto previousRange = framebufferResolveRange(previous.resolveSubresources, previous.resolveTexture->getDesc());
                if (previousRange.baseMipLevel == destRange.baseMipLevel &&
                    previousRange.baseArraySlice < destRange.baseArraySlice + destRange.numArraySlices &&
                    destRange.baseArraySlice < previousRange.baseArraySlice + previousRange.numArraySlices)
                    return "Framebuffer color resolve destinations must not overlap";
            }
        }

        return nullptr;
    }

    inline const char* validateFramebufferLoadStoreOps(const FramebufferDesc& desc)
    {
        const auto validateAttachment = [](const FramebufferAttachment& attachment) -> const char* {
            if (!hasAttachmentLoadStoreOps(attachment))
                return nullptr;
            if (!attachment.valid())
                return "Framebuffer load/store operations require a texture";
            if (attachment.isReadOnly)
                return "Read-only framebuffer attachments require Load and Store";
            if ((attachment.loadOp != AttachmentLoadOp::Load && attachment.loadOp != AttachmentLoadOp::Clear) ||
                (attachment.storeOp != AttachmentStoreOp::Store && attachment.storeOp != AttachmentStoreOp::Discard))
                return "Invalid framebuffer attachment load or store operation";
            return nullptr;
        };

        if (hasAttachmentLoadStoreOps(desc.shadingRateAttachment))
            return "Framebuffer load/store operations are unavailable for shading rate attachments";
        if (const char* error = validateAttachment(desc.depthAttachment))
            return error;
        if (desc.depthAttachment.loadOp == AttachmentLoadOp::Clear &&
            !(desc.depthAttachment.clearDepth >= 0.f && desc.depthAttachment.clearDepth <= 1.f))
            return "Framebuffer attachment clear depth must be between zero and one";

        for (const auto& attachment : desc.colorAttachments)
        {
            if (const char* error = validateAttachment(attachment))
                return error;
            if (attachment.loadOp != AttachmentLoadOp::Clear)
                continue;

            const Format format = attachment.format == Format::UNKNOWN ? attachment.texture->getDesc().format : attachment.format;
            const auto& formatInfo = getFormatInfo(format);
            const auto& color = attachment.clearColor;
            for (double component : { color.r, color.g, color.b, color.a })
            {
                if (!std::isfinite(component))
                    return "Framebuffer attachment clear color must be finite";
                if (formatInfo.kind == FormatKind::Integer)
                {
                    const double minValue = formatInfo.isSigned ? double((std::numeric_limits<int32_t>::min)()) : 0.;
                    const double maxValue = formatInfo.isSigned ? double((std::numeric_limits<int32_t>::max)()) :
                        double((std::numeric_limits<uint32_t>::max)());
                    if (component < minValue || component > maxValue || component != std::trunc(component))
                        return "Integer framebuffer attachments require integer clear color components in range";
                }
            }
        }

        return nullptr;
    }
}
