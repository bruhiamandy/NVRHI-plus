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
