#include "webgpu-backend.h"

#include <cstring>
#include <limits>

namespace nvrhi::webgpu
{
    namespace
    {
        bool bufferRange(const Buffer& buffer, uint64_t offset, uint64_t size, WGPUBufferUsage usage)
        {
            return (offset % 4 == 0) && (size % 4 == 0) && offset <= buffer.desc.byteSize &&
                size <= buffer.desc.byteSize - offset && (wgpuBufferGetUsage(buffer.native.get()) & usage) != 0;
        }

        NativeBuffer createUploadBuffer(Context& context, uint64_t size)
        {
            if (size > context.limits.maxBufferSize || size > std::numeric_limits<size_t>::max())
            {
                context.error("WebGPU upload exceeds the native buffer size limit");
                return {};
            }

            WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
            desc.size = size;
            desc.usage = WGPUBufferUsage_CopySrc;
            desc.mappedAtCreation = true;
            return context.createBuffer(desc);
        }

        bool transferSlice(const TextureDesc& desc, const TextureSlice& requested, TextureSlice& slice)
        {
            if (desc.sampleCount != 1 || !resolveSlice(desc, requested, slice))
                return false;

            const uint32_t block = getFormatInfo(desc.format).blockSize;
            if (block == 1)
                return true;

            const auto full = TextureSlice().setMipLevel(slice.mipLevel).resolve(desc);
            return slice.x % block == 0 && slice.y % block == 0 &&
                (slice.width % block == 0 || slice.width == full.width - slice.x) &&
                (slice.height % block == 0 || slice.height == full.height - slice.y);
        }

        WGPUExtent3D copyExtent(const TextureSlice& slice, Format format)
        {
            const auto block = getFormatInfo(format).blockSize;
            return { uint32_t(align(slice.width, block)), uint32_t(align(slice.height, block)), slice.depth };
        }

        bool equalExtent(const TextureSlice& a, const TextureSlice& b)
        {
            return a.width == b.width && a.height == b.height && a.depth == b.depth;
        }

        bool textureUsage(const Texture& texture, WGPUTextureUsage usage)
        {
            return (wgpuTextureGetUsage(texture.native.get()) & usage) != 0;
        }

        WGPUTexelCopyTextureInfo copyTextureInfo(const Texture& texture, const TextureSlice& slice)
        {
            WGPUTexelCopyTextureInfo result = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
            result.texture = texture.native.get();
            result.mipLevel = slice.mipLevel;
            result.origin = { slice.x, slice.y, slice.z + slice.arraySlice };
            result.aspect = copyAspect(texture.desc.format);
            return result;
        }

        bool renderable2D(const Texture& texture)
        {
            return textureDimension(texture.desc.dimension) == WGPUTextureDimension_2D &&
                textureUsage(texture, WGPUTextureUsage_RenderAttachment);
        }

        NativeView attachmentView(Texture& texture, MipLevel mip, ArraySlice layer)
        {
            return texture.createView(texture.desc.format, TextureSubresourceSet(mip, 1, layer, 1),
                TextureDimension::Texture2D, WGPUTextureAspect_All, WGPUTextureUsage_RenderAttachment);
        }

        TextureSubresourceSet attachmentRange(const TextureDesc& desc, TextureSubresourceSet range)
        {
            if (range.baseMipLevel >= desc.mipLevels || range.baseArraySlice >= desc.arraySize)
                return TextureSubresourceSet(0, 0, 0, 0);
            range.numMipLevels = std::min(range.numMipLevels, desc.mipLevels - range.baseMipLevel);
            range.numArraySlices = std::min(range.numArraySlices, desc.arraySize - range.baseArraySlice);
            return range;
        }

        void attachmentPass(WGPUCommandEncoder encoder, const WGPURenderPassDescriptor& descriptor)
        {
            NativeHandle<WGPURenderPassEncoder, wgpuRenderPassEncoderRelease> pass(
                wgpuCommandEncoderBeginRenderPass(encoder, &descriptor));
            if (pass)
                wgpuRenderPassEncoderEnd(pass.get());
        }
    }

    void CommandList::writeBuffer(IBuffer* resource, const void* data, size_t size, uint64_t offset)
    {
        if (!checkOpen() || size == 0)
            return;

        auto* buffer = cast<Buffer>(resource, context.get());
        if (!buffer || !data || !bufferRange(*buffer, offset, size, WGPUBufferUsage_CopyDst))
        {
            context->error("WebGPU buffer uploads need a valid four-byte-aligned destination range");
            return;
        }

        auto upload = createUploadBuffer(*context, size);
        if (!upload)
            return;

        void* mapped = wgpuBufferGetMappedRange(upload.get(), 0, size);
        if (!mapped)
        {
            context->error("WebGPU could not map the upload buffer");
            return;
        }
        std::memcpy(mapped, data, size);
        wgpuBufferUnmap(upload.get());

        endPass();
        track(buffer->native.get(), resource);
        if (record("upload buffer", [&] {
            wgpuCommandEncoderCopyBufferToBuffer(encoder.get(), upload.get(), 0, buffer->native.get(), offset, size);
        }))
            memoryUsage.uploadBytes += size;
    }

    void CommandList::clearBufferUInt(IBuffer* resource, uint32_t value)
    {
        if (!checkOpen())
            return;

        auto* buffer = cast<Buffer>(resource, context.get());
        if (!buffer || !bufferRange(*buffer, 0, buffer->desc.byteSize, WGPUBufferUsage_CopyDst))
        {
            context->error("WebGPU buffer clears need a four-byte-aligned copy-destination buffer");
            return;
        }

        const uint64_t size = buffer->desc.byteSize;
        if (value == 0)
        {
            endPass();
            track(buffer->native.get(), resource);
            record("clear buffer", [&] {
                wgpuCommandEncoderClearBuffer(encoder.get(), buffer->native.get(), 0, size);
            });
            return;
        }

        auto upload = createUploadBuffer(*context, size);
        if (!upload)
            return;

        auto* mapped = static_cast<uint32_t*>(wgpuBufferGetMappedRange(upload.get(), 0, size_t(size)));
        if (!mapped)
        {
            context->error("WebGPU could not map the upload buffer for a clear");
            return;
        }
        std::fill_n(mapped, size_t(size / 4), value);
        wgpuBufferUnmap(upload.get());

        endPass();
        track(buffer->native.get(), resource);
        if (record("clear buffer", [&] {
            wgpuCommandEncoderCopyBufferToBuffer(encoder.get(), upload.get(), 0, buffer->native.get(), 0, size);
        }))
            memoryUsage.uploadBytes += size;
    }

    void CommandList::copyBuffer(IBuffer* destination, uint64_t destOffset, IBuffer* source, uint64_t srcOffset, uint64_t size)
    {
        if (!checkOpen() || size == 0)
            return;

        auto* dest = cast<Buffer>(destination, context.get());
        auto* src = cast<Buffer>(source, context.get());
        if (!dest || !src || dest->native == src->native ||
            !bufferRange(*dest, destOffset, size, WGPUBufferUsage_CopyDst) ||
            !bufferRange(*src, srcOffset, size, WGPUBufferUsage_CopySrc))
        {
            context->error("WebGPU buffer copies need distinct buffers and valid four-byte-aligned ranges");
            return;
        }

        endPass();
        track(dest->native.get(), destination);
        track(src->native.get(), source);
        record("copy buffer", [&] {
            wgpuCommandEncoderCopyBufferToBuffer(encoder.get(), src->native.get(), srcOffset, dest->native.get(), destOffset, size);
        });
    }

    void CommandList::copyTexture(ITexture* destination, const TextureSlice& destSlice,
        ITexture* source, const TextureSlice& srcSlice)
    {
        if (!checkOpen())
            return;

        auto* dest = cast<Texture>(destination, context.get());
        auto* src = cast<Texture>(source, context.get());
        TextureSlice dstRegion, srcRegion;
        if (!dest || !src || dest->native == src->native || dest->desc.format != src->desc.format ||
            !textureUsage(*dest, WGPUTextureUsage_CopyDst) || !textureUsage(*src, WGPUTextureUsage_CopySrc) ||
            !transferSlice(dest->desc, destSlice, dstRegion) || !transferSlice(src->desc, srcSlice, srcRegion) ||
            !equalExtent(dstRegion, srcRegion))
        {
            context->error("WebGPU texture copies need distinct compatible textures and matching copy regions");
            return;
        }

        const auto& format = getFormatInfo(src->desc.format);
        if (format.hasDepth || format.hasStencil)
        {
            const auto srcMip = TextureSlice().setMipLevel(srcRegion.mipLevel).resolve(src->desc);
            const auto dstMip = TextureSlice().setMipLevel(dstRegion.mipLevel).resolve(dest->desc);
            if (!equalExtent(srcMip, srcRegion) || !equalExtent(dstMip, dstRegion))
            {
                context->error("WebGPU depth/stencil texture copies need entire subresources");
                return;
            }
        }

        auto dstInfo = copyTextureInfo(*dest, dstRegion);
        auto srcInfo = copyTextureInfo(*src, srcRegion);
        dstInfo.aspect = WGPUTextureAspect_All;
        srcInfo.aspect = WGPUTextureAspect_All;
        const auto extent = copyExtent(srcRegion, src->desc.format);
        endPass();
        record("copy texture", [&] {
            wgpuCommandEncoderCopyTextureToTexture(encoder.get(), &srcInfo, &dstInfo, &extent);
        });
    }

    void CommandList::copyTexture(IStagingTexture* dest, const TextureSlice& destSlice,
        ITexture* src, const TextureSlice& srcSlice)
    {
        copyStaging(dest, destSlice, src, srcSlice, CpuAccessMode::Read);
    }

    void CommandList::copyTexture(ITexture* dest, const TextureSlice& destSlice,
        IStagingTexture* src, const TextureSlice& srcSlice)
    {
        copyStaging(src, srcSlice, dest, destSlice, CpuAccessMode::Write);
    }

    void CommandList::copyStaging(IStagingTexture* stagingResource, const TextureSlice& stagingSlice,
        ITexture* textureResource, const TextureSlice& textureSlice, CpuAccessMode direction)
    {
        if (!checkOpen())
            return;

        auto* staging = cast<StagingTexture>(stagingResource, context.get());
        auto* texture = cast<Texture>(textureResource, context.get());
        const bool reading = direction == CpuAccessMode::Read;
        TextureSlice hostRegion, deviceRegion;
        if (!staging || !texture || staging->access != direction || staging->desc.format != texture->desc.format ||
            !textureUsage(*texture, reading ? WGPUTextureUsage_CopySrc : WGPUTextureUsage_CopyDst) ||
            !transferSlice(staging->desc, stagingSlice, hostRegion) ||
            !transferSlice(texture->desc, textureSlice, deviceRegion) || !equalExtent(hostRegion, deviceRegion))
        {
            context->error("Invalid WebGPU staging transfer, access or subresources");
            return;
        }

        const auto& format = getFormatInfo(texture->desc.format);
        const auto& subresource = staging->subresource(hostRegion);
        const uint64_t offset = subresource.offset + uint64_t(hostRegion.z) * subresource.rowPitch * subresource.rows +
            uint64_t(hostRegion.y / format.blockSize) * subresource.rowPitch +
            uint64_t(hostRegion.x / format.blockSize) * format.bytesPerBlock;
        if (format.hasDepth && (offset % 4 != 0 || (!reading && texture->desc.format != Format::D16)))
        {
            context->error("Unsupported WebGPU staging transfer for this depth subresource");
            return;
        }

        WGPUTexelCopyBufferInfo bufferInfo = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
        bufferInfo.buffer = staging->native.get();
        bufferInfo.layout.offset = offset;
        bufferInfo.layout.bytesPerRow = subresource.rowPitch;
        bufferInfo.layout.rowsPerImage = subresource.rows;
        const auto textureInfo = copyTextureInfo(*texture, deviceRegion);
        const auto extent = copyExtent(deviceRegion, texture->desc.format);
        endPass();
        track(staging->native.get(), stagingResource);
        record("copy staging texture", [&] {
            if (reading)
                wgpuCommandEncoderCopyTextureToBuffer(encoder.get(), &textureInfo, &bufferInfo, &extent);
            else
                wgpuCommandEncoderCopyBufferToTexture(encoder.get(), &bufferInfo, &textureInfo, &extent);
        });
    }

    void CommandList::writeTexture(ITexture* destination, uint32_t arraySlice, uint32_t mipLevel,
        const void* data, size_t rowPitch, size_t depthPitch)
    {
        if (!checkOpen())
            return;

        auto* texture = cast<Texture>(destination, context.get());
        TextureSlice slice;
        if (!texture || !data || !textureUsage(*texture, WGPUTextureUsage_CopyDst) ||
            !transferSlice(texture->desc, TextureSlice().setMipLevel(mipLevel).setArraySlice(arraySlice), slice))
        {
            context->error("Invalid WebGPU texture upload, destination or subresource");
            return;
        }

        const auto& format = getFormatInfo(texture->desc.format);
        if (format.hasDepth || format.hasStencil)
        {
            context->error("WebGPU texture uploads require a color texture");
            return;
        }

        const auto extent = copyExtent(slice, texture->desc.format);
        const size_t rowBytes = size_t(extent.width / format.blockSize) * format.bytesPerBlock;
        const size_t rows = extent.height / format.blockSize;
        const size_t sizeLimit = std::numeric_limits<size_t>::max();
        if (rowPitch == 0 && rows == 1)
            rowPitch = rowBytes;
        if (rowPitch < rowBytes || rowPitch > sizeLimit / rows)
        {
            context->error("Invalid WebGPU source row pitch");
            return;
        }
        if (depthPitch == 0)
            depthPitch = rowPitch * rows;
        if (depthPitch < (rows - 1) * rowPitch + rowBytes || depthPitch > sizeLimit / slice.depth)
        {
            context->error("Invalid WebGPU source depth pitch");
            return;
        }

        const uint64_t uploadRow = align(rowBytes, 256);
        const uint64_t uploadDepth = uploadRow * rows;
        const uint64_t size = uploadDepth * slice.depth;
        auto upload = createUploadBuffer(*context, size);
        if (!upload)
            return;

        auto* mapped = static_cast<uint8_t*>(wgpuBufferGetMappedRange(upload.get(), 0, size_t(size)));
        if (!mapped)
        {
            context->error("WebGPU could not map the texture upload buffer");
            return;
        }
        const auto* source = static_cast<const uint8_t*>(data);
        for (size_t z = 0; z < slice.depth; ++z)
            for (size_t y = 0; y < rows; ++y)
                std::memcpy(mapped + z * uploadDepth + y * uploadRow, source + z * depthPitch + y * rowPitch, rowBytes);
        wgpuBufferUnmap(upload.get());

        WGPUTexelCopyBufferInfo bufferInfo = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
        bufferInfo.buffer = upload.get();
        bufferInfo.layout.bytesPerRow = uint32_t(uploadRow);
        bufferInfo.layout.rowsPerImage = uint32_t(rows);
        const auto textureInfo = copyTextureInfo(*texture, slice);
        endPass();
        if (record("upload texture", [&] {
            wgpuCommandEncoderCopyBufferToTexture(encoder.get(), &bufferInfo, &textureInfo, &extent);
        }))
            memoryUsage.uploadBytes += size;
    }

    void CommandList::clearTextureFloat(ITexture* texture, TextureSubresourceSet subresources, const Color& color)
    {
        clearColor(texture, subresources, { color.r, color.g, color.b, color.a }, false);
    }

    void CommandList::clearTextureUInt(ITexture* texture, TextureSubresourceSet subresources, uint32_t color)
    {
        const double value = color;
        clearColor(texture, subresources, { value, value, value, value }, true);
    }

    void CommandList::clearColor(ITexture* resource, TextureSubresourceSet subresources, WGPUColor color, bool integer)
    {
        if (!checkOpen())
            return;

        auto* texture = cast<Texture>(resource, context.get());
        if (!texture || !renderable2D(*texture))
        {
            context->error("WebGPU color clears need a renderable 2D texture");
            return;
        }

        const auto& format = getFormatInfo(texture->desc.format);
        if (format.hasDepth || format.hasStencil || integer != (format.kind == FormatKind::Integer))
        {
            context->error("WebGPU color clear does not match the texture format");
            return;
        }

        endPass();
        const auto range = attachmentRange(texture->desc, subresources);
        for (MipLevel mip = range.baseMipLevel; mip < range.baseMipLevel + range.numMipLevels; ++mip)
        {
            for (ArraySlice layer = range.baseArraySlice; layer < range.baseArraySlice + range.numArraySlices; ++layer)
            {
                auto view = attachmentView(*texture, mip, layer);
                if (!view)
                    return;
                WGPURenderPassColorAttachment attachment = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
                attachment.view = view.get();
                attachment.loadOp = WGPULoadOp_Clear;
                attachment.storeOp = WGPUStoreOp_Store;
                attachment.clearValue = color;
                WGPURenderPassDescriptor pass = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
                pass.colorAttachmentCount = 1;
                pass.colorAttachments = &attachment;
                if (!record("clear color texture", [&] { attachmentPass(encoder.get(), pass); }))
                    return;
            }
        }
    }

    void CommandList::clearDepthStencilTexture(ITexture* resource, TextureSubresourceSet subresources,
        bool clearDepth, float depth, bool clearStencil, uint8_t stencil)
    {
        if (!checkOpen() || (!clearDepth && !clearStencil))
            return;

        auto* texture = cast<Texture>(resource, context.get());
        if (!texture || !renderable2D(*texture))
        {
            context->error("WebGPU depth/stencil clears need a renderable 2D texture");
            return;
        }

        const auto& format = getFormatInfo(texture->desc.format);
        if ((clearDepth && (!format.hasDepth || !(depth >= 0.f && depth <= 1.f))) || (clearStencil && !format.hasStencil))
        {
            context->error("Invalid WebGPU depth/stencil clear");
            return;
        }

        endPass();
        const auto range = attachmentRange(texture->desc, subresources);
        for (MipLevel mip = range.baseMipLevel; mip < range.baseMipLevel + range.numMipLevels; ++mip)
        {
            for (ArraySlice layer = range.baseArraySlice; layer < range.baseArraySlice + range.numArraySlices; ++layer)
            {
                auto view = attachmentView(*texture, mip, layer);
                if (!view)
                    return;
                WGPURenderPassDepthStencilAttachment attachment = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
                attachment.view = view.get();
                if (format.hasDepth)
                {
                    attachment.depthLoadOp = clearDepth ? WGPULoadOp_Clear : WGPULoadOp_Load;
                    attachment.depthStoreOp = WGPUStoreOp_Store;
                    attachment.depthClearValue = depth;
                }
                if (format.hasStencil)
                {
                    attachment.stencilLoadOp = clearStencil ? WGPULoadOp_Clear : WGPULoadOp_Load;
                    attachment.stencilStoreOp = WGPUStoreOp_Store;
                    attachment.stencilClearValue = stencil;
                }
                WGPURenderPassDescriptor pass = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
                pass.depthStencilAttachment = &attachment;
                if (!record("clear depth/stencil texture", [&] { attachmentPass(encoder.get(), pass); }))
                    return;
            }
        }
    }

    void CommandList::resolveTexture(ITexture* destination, const TextureSubresourceSet& destSubresources,
        ITexture* source, const TextureSubresourceSet& srcSubresources)
    {
        if (!checkOpen())
            return;

        auto* dest = cast<Texture>(destination, context.get());
        auto* src = cast<Texture>(source, context.get());
        if (!dest || !src || !renderable2D(*dest) || !renderable2D(*src) ||
            dest->desc.sampleCount != 1 || src->desc.sampleCount != 4 || dest->desc.format != src->desc.format)
        {
            context->error("WebGPU resolves need compatible renderable textures and a four-sample source");
            return;
        }

        const auto& format = getFormatInfo(src->desc.format);
        const auto srcRange = attachmentRange(src->desc, srcSubresources);
        const auto dstRange = attachmentRange(dest->desc, destSubresources);
        const auto srcSlice = TextureSlice().setMipLevel(srcRange.baseMipLevel).resolve(src->desc);
        const auto dstSlice = TextureSlice().setMipLevel(dstRange.baseMipLevel).resolve(dest->desc);
        if (format.hasDepth || format.hasStencil || format.kind == FormatKind::Integer ||
            srcRange.numMipLevels != 1 || dstRange.numMipLevels != 1 ||
            srcRange.numArraySlices != dstRange.numArraySlices || !equalExtent(srcSlice, dstSlice))
        {
            context->error("WebGPU resolves require matching single-mip color subresources");
            return;
        }

        endPass();
        for (ArraySlice layer = 0; layer < srcRange.numArraySlices; ++layer)
        {
            auto srcView = attachmentView(*src, srcRange.baseMipLevel, srcRange.baseArraySlice + layer);
            auto dstView = attachmentView(*dest, dstRange.baseMipLevel, dstRange.baseArraySlice + layer);
            if (!srcView || !dstView)
                return;
            WGPURenderPassColorAttachment attachment = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
            attachment.view = srcView.get();
            attachment.resolveTarget = dstView.get();
            attachment.loadOp = WGPULoadOp_Load;
            attachment.storeOp = WGPUStoreOp_Store;
            WGPURenderPassDescriptor pass = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
            pass.colorAttachmentCount = 1;
            pass.colorAttachments = &attachment;
            if (!record("resolve texture", [&] { attachmentPass(encoder.get(), pass); }))
                return;
        }
    }
}
