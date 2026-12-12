#include "webgpu-backend.h"

#include <cmath>

namespace nvrhi::webgpu
{
    namespace
    {
        WGPUIndexFormat indexFormat(Format format)
        {
            switch (format)
            {
            case Format::R16_UINT: return WGPUIndexFormat_Uint16;
            case Format::R32_UINT: return WGPUIndexFormat_Uint32;
            default: return WGPUIndexFormat_Undefined;
            }
        }

        bool hasUsage(const Buffer* buffer, WGPUBufferUsage usage)
        {
            return buffer && (wgpuBufferGetUsage(buffer->native.get()) & usage) == usage;
        }

        bool validIndirectRange(const Buffer* buffer, uint64_t offset, uint64_t size)
        {
            return hasUsage(buffer, WGPUBufferUsage_Indirect) && offset % 4 == 0 &&
                offset <= buffer->desc.byteSize && size <= buffer->desc.byteSize - offset;
        }

        bool validViewport(const Viewport& viewport, const FramebufferInfoEx& framebuffer)
        {
            return std::isfinite(viewport.minX) && std::isfinite(viewport.minY) &&
                std::isfinite(viewport.maxX) && std::isfinite(viewport.maxY) &&
                viewport.minX >= 0.f && viewport.minY >= 0.f &&
                viewport.maxX <= float(framebuffer.width) && viewport.maxY <= float(framebuffer.height) &&
                viewport.maxX > viewport.minX && viewport.maxY > viewport.minY &&
                viewport.minZ >= 0.f && viewport.maxZ <= 1.f && viewport.minZ <= viewport.maxZ;
        }

        Rect renderScissor(const Rect& scissor, const FramebufferInfoEx& framebuffer)
        {
            return Rect(
                std::clamp(scissor.minX, 0, int(framebuffer.width)),
                std::clamp(scissor.maxX, 0, int(framebuffer.width)),
                std::clamp(scissor.minY, 0, int(framebuffer.height)),
                std::clamp(scissor.maxY, 0, int(framebuffer.height)));
        }

        bool stencilWrites(const DepthStencilState& depth, RasterCullMode cull)
        {
            if (!depth.stencilEnable || depth.stencilWriteMask == 0)
                return false;

            const auto writes = [](const DepthStencilState::StencilOpDesc& face) {
                return face.failOp != StencilOp::Keep || face.depthFailOp != StencilOp::Keep || face.passOp != StencilOp::Keep;
            };
            return (cull != RasterCullMode::Front && writes(depth.frontFaceStencil)) ||
                (cull != RasterCullMode::Back && writes(depth.backFaceStencil));
        }

        const PipelineBindings& graphicsBindings(const GraphicsPipeline& pipeline, WGPUIndexFormat format)
        {
            if (format == WGPUIndexFormat_Uint16 && pipeline.strip16)
                return pipeline.strip16Bindings;
            if (format == WGPUIndexFormat_Uint32 && pipeline.strip32)
                return pipeline.strip32Bindings;
            return pipeline.bindings;
        }

        WGPURenderPipeline graphicsPipeline(const GraphicsPipeline& pipeline, WGPUIndexFormat format)
        {
            if (format == WGPUIndexFormat_Uint16 && pipeline.strip16)
                return pipeline.strip16.get();
            if (format == WGPUIndexFormat_Uint32 && pipeline.strip32)
                return pipeline.strip32.get();
            return pipeline.native.get();
        }
    }

    CommandList::CommandList(Device* device, const CommandListParameters& desc)
        : context(device->context)
        , device(device)
        , desc(desc)
    {
    }

    CommandList::~CommandList() = default;

    IDevice* CommandList::getDevice()
    {
        return device.Get();
    }

    void CommandList::unsupported(std::string_view operation) const
    {
        context->error("WebGPU does not support " + std::string(operation));
    }

    bool CommandList::checkOpen() const
    {
        if (!encoder)
        {
            context->error("WebGPU command list must be open before recording");
            return false;
        }
        return !recordingFailed;
    }

    void CommandList::open()
    {
        if (encoder)
        {
            context->error("WebGPU command list is already open");
            return;
        }

        recordingFailed = false;
        openMarkers = 0;
        commandBuffer.reset();
        mappedBuffers.clear();
        memoryUsage = {};
        encoder = context->createChecked<decltype(encoder)>("create command encoder",
            [&] { return wgpuDeviceCreateCommandEncoder(context->device.get(), nullptr); });
    }

    void CommandList::close()
    {
        if (!encoder)
        {
            context->error("WebGPU command list must be open before closing");
            return;
        }

        clearState();
        if (openMarkers != 0 && !recordingFailed)
        {
            context->error("WebGPU command list closed with unbalanced debug markers");
            recordingFailed = true;
        }

        if (!recordingFailed)
        {
            commandBuffer = context->createChecked<decltype(commandBuffer)>("finish command encoder",
                [&] { return wgpuCommandEncoderFinish(encoder.get(), nullptr); });
        }
        encoder.reset();
        if (!commandBuffer)
        {
            mappedBuffers.clear();
            memoryUsage = {};
        }
    }

    void CommandList::endPass()
    {
        if (renderPass)
        {
            record("end render pass", [&] { wgpuRenderPassEncoderEnd(renderPass.get()); });
            renderPass.reset();
        }
        if (computePass)
        {
            record("end compute pass", [&] { wgpuComputePassEncoderEnd(computePass.get()); });
            computePass.reset();
        }
    }

    void CommandList::clearState()
    {
        resetState();
        lastRenderFramebuffer = nullptr;
    }

    void CommandList::resetState()
    {
        endPass();
        graphics = {};
        compute = {};
        bindGroups.clear();
        stateResources.clear();
    }

    void CommandList::track(WGPUBuffer buffer, IResource* resource)
    {
        constexpr WGPUBufferUsage mappedUsage = WGPUBufferUsage_MapRead | WGPUBufferUsage_MapWrite;
        if (!(wgpuBufferGetUsage(buffer) & mappedUsage))
            return;

        auto matches = [buffer](const auto& tracked) { return tracked.first == buffer; };
        if (std::find_if(mappedBuffers.begin(), mappedBuffers.end(), matches) == mappedBuffers.end())
            mappedBuffers.emplace_back(buffer, resource);
    }

    bool CommandList::prepareBindings(const BindingLayoutVector& layouts, const PipelineBindings& pipelineBindings,
        const BindingSetVector& bindingSets, std::vector<NativeBindGroup>& groups,
        std::vector<RefCountPtr<IResource>>& resources)
    {
        if (bindingSets.size() != layouts.size())
        {
            context->error("WebGPU command state requires one binding set per pipeline binding layout");
            return false;
        }

        for (size_t i = 0; i < bindingSets.size(); ++i)
        {
            const auto* set = cast<BindingSet>(bindingSets[i], context.get());
            if (!set || set->layout.Get() != layouts[i].Get())
            {
                context->error("WebGPU binding set layout does not match the pipeline");
                return false;
            }

            const auto& layout = pipelineBindings.nativeLayouts[i];
            if (!layout)
            {
                groups.emplace_back();
                continue;
            }

            auto group = set->materialize(layout.get());
            if (!group)
                return false;

            groups.push_back(std::move(group));
            resources.insert(resources.end(), set->resources.begin(), set->resources.end());
        }
        return true;
    }

    void CommandList::setGraphicsState(const GraphicsState& state)
    {
        if (!checkOpen())
            return;
        resetState();
        if (recordingFailed)
            return;

        auto* pipeline = cast<GraphicsPipeline>(state.pipeline, context.get());
        auto* framebuffer = cast<Framebuffer>(state.framebuffer, context.get());
        if (!pipeline || !framebuffer || pipeline->framebufferInfo != framebuffer->info || state.shadingRateState.enabled ||
            state.viewport.viewports.size() > 1 || state.viewport.scissorRects.size() > 1 ||
            (!state.viewport.viewports.empty() && !validViewport(state.viewport.viewports[0], framebuffer->info)))
        {
            context->error("Invalid WebGPU graphics state, framebuffer, viewport or scissor");
            return;
        }

        const auto& depthState = pipeline->desc.renderState.depthStencilState;
        if (framebuffer->desc.depthAttachment.isReadOnly &&
            ((depthState.depthTestEnable && depthState.depthWriteEnable) ||
                stencilWrites(depthState, pipeline->desc.renderState.rasterState.cullMode)))
        {
            context->error("WebGPU graphics pipeline uses a read-only depth-stencil attachment for writing");
            return;
        }

        std::vector<RefCountPtr<IResource>> resources;
        resources.emplace_back(pipeline);
        resources.emplace_back(framebuffer);

        if (state.indexBuffer.buffer)
        {
            auto* index = cast<Buffer>(state.indexBuffer.buffer, context.get());
            const WGPUIndexFormat format = indexFormat(state.indexBuffer.format);
            const uint32_t elementSize = format == WGPUIndexFormat_Uint16 ? 2 : 4;
            if (!hasUsage(index, WGPUBufferUsage_Index) || format == WGPUIndexFormat_Undefined ||
                state.indexBuffer.offset >= index->desc.byteSize || state.indexBuffer.offset % elementSize != 0 ||
                (index->desc.byteSize - state.indexBuffer.offset) < elementSize)
            {
                context->error("Invalid WebGPU index buffer, format or offset");
                return;
            }
            resources.emplace_back(index);
        }

        auto* input = static_cast<InputLayout*>(pipeline->desc.inputLayout.Get());
        bool slots[c_MaxVertexAttributes]{};
        for (const auto& binding : state.vertexBuffers)
        {
            auto* vertex = cast<Buffer>(binding.buffer, context.get());
            if (!hasUsage(vertex, WGPUBufferUsage_Vertex) || binding.slot >= c_MaxVertexAttributes ||
                binding.slot >= context->limits.maxVertexBuffers || slots[binding.slot] ||
                binding.offset >= vertex->desc.byteSize || binding.offset % 4 != 0)
            {
                context->error("Invalid WebGPU vertex buffer slot, resource or offset");
                return;
            }
            slots[binding.slot] = true;
            resources.emplace_back(vertex);
        }
        if (input)
        {
            for (size_t slot = 0; slot < input->buffers.size(); ++slot)
            {
                if (input->buffers[slot].attributeCount != 0 && (slot >= c_MaxVertexAttributes || !slots[slot]))
                {
                    context->error("WebGPU graphics state is missing a required vertex buffer");
                    return;
                }
            }
        }

        for (IBuffer* buffer : { state.indirectParams, state.indirectCountBuffer })
        {
            if (buffer)
            {
                auto* indirect = cast<Buffer>(buffer, context.get());
                if (!hasUsage(indirect, WGPUBufferUsage_Indirect))
                {
                    context->error("Invalid WebGPU graphics indirect argument buffer");
                    return;
                }
                resources.emplace_back(indirect);
            }
        }

        WGPUIndexFormat format = state.indexBuffer.buffer ? indexFormat(state.indexBuffer.format) : WGPUIndexFormat_Undefined;
        std::vector<NativeBindGroup> groups;
        if (!prepareBindings(pipeline->desc.bindingLayouts, graphicsBindings(*pipeline, format), state.bindings, groups, resources))
            return;

        graphics = state;
        bindGroups = std::move(groups);
        stateResources = std::move(resources);
        if (lastRenderFramebuffer.Get() != framebuffer)
        {
            lastRenderFramebuffer = nullptr;
            if (framebuffer->hasAttachmentOps)
                beginRender(false);
        }
    }

    bool CommandList::beginRender(bool indexed)
    {
        if (!checkOpen())
            return false;
        if (!graphics.pipeline || (indexed && !graphics.indexBuffer.buffer))
        {
            context->error("WebGPU draw requires graphics state and indexed draws require an index buffer");
            return false;
        }
        if (renderPass)
            return true;

        endPass();
        auto* framebuffer = static_cast<Framebuffer*>(graphics.framebuffer);
        auto* pipeline = static_cast<GraphicsPipeline*>(graphics.pipeline);
        const bool firstPass = lastRenderFramebuffer.Get() != framebuffer;
        WGPUIndexFormat format = graphics.indexBuffer.buffer ? indexFormat(graphics.indexBuffer.format) : WGPUIndexFormat_Undefined;
        WGPURenderPassColorAttachment colors[c_MaxRenderTargets];
        for (size_t i = 0; i < framebuffer->colorViews.size(); ++i)
        {
            const auto& attachment = framebuffer->desc.colorAttachments[i];
            const auto& clear = attachment.clearColor;
            colors[i] = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
            colors[i].view = framebuffer->colorViews[i].get();
            colors[i].resolveTarget = framebuffer->resolveViews[i].get();
            colors[i].loadOp = firstPass && attachment.loadOp == AttachmentLoadOp::Clear ? WGPULoadOp_Clear : WGPULoadOp_Load;
            colors[i].storeOp = attachment.storeOp == AttachmentStoreOp::Discard ? WGPUStoreOp_Discard : WGPUStoreOp_Store;
            colors[i].clearValue = { clear.r, clear.g, clear.b, clear.a };
        }

        WGPURenderPassDepthStencilAttachment depth = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
        WGPURenderPassDescriptor nativeDesc = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
        nativeDesc.colorAttachmentCount = framebuffer->colorViews.size();
        nativeDesc.colorAttachments = colors;
        if (framebuffer->depthView)
        {
            const auto& attachment = framebuffer->desc.depthAttachment;
            const bool readOnly = attachment.isReadOnly;
            const auto& info = getFormatInfo(framebuffer->info.depthFormat);
            depth.view = framebuffer->depthView.get();
            depth.depthReadOnly = readOnly;
            depth.stencilReadOnly = readOnly && info.hasStencil;
            if (!readOnly)
            {
                depth.depthLoadOp = firstPass && attachment.loadOp == AttachmentLoadOp::Clear ? WGPULoadOp_Clear : WGPULoadOp_Load;
                depth.depthStoreOp = attachment.storeOp == AttachmentStoreOp::Discard ? WGPUStoreOp_Discard : WGPUStoreOp_Store;
                depth.depthClearValue = attachment.clearDepth;
                if (info.hasStencil)
                {
                    depth.stencilLoadOp = depth.depthLoadOp;
                    depth.stencilStoreOp = depth.depthStoreOp;
                    depth.stencilClearValue = attachment.clearStencil;
                }
            }
            nativeDesc.depthStencilAttachment = &depth;
        }

        if (!record("begin render pass", [&] { renderPass.reset(wgpuCommandEncoderBeginRenderPass(encoder.get(), &nativeDesc)); }))
            return false;

        lastRenderFramebuffer = framebuffer;
        auto pass = renderPass.get();
        const auto& bindings = graphicsBindings(*pipeline, format);
        for (const auto& resource : stateResources)
        {
            if (auto* buffer = dynamic_cast<Buffer*>(resource.Get()))
                track(buffer->native.get(), buffer);
        }

        return record("set render state", [&] {
            wgpuRenderPassEncoderSetPipeline(pass, graphicsPipeline(*pipeline, format));
            for (size_t i = 0; i < bindGroups.size(); ++i)
            {
                if (bindGroups[i])
                    wgpuRenderPassEncoderSetBindGroup(pass, bindings.groups[i], bindGroups[i].get(), 0, nullptr);
            }

            for (const auto& binding : graphics.vertexBuffers)
            {
                auto* buffer = static_cast<Buffer*>(binding.buffer);
                wgpuRenderPassEncoderSetVertexBuffer(pass, binding.slot, buffer->native.get(), binding.offset,
                    buffer->desc.byteSize - binding.offset);
            }

            if (graphics.indexBuffer.buffer)
            {
                auto* buffer = static_cast<Buffer*>(graphics.indexBuffer.buffer);
                const uint32_t elementSize = format == WGPUIndexFormat_Uint16 ? 2 : 4;
                uint64_t size = buffer->desc.byteSize - graphics.indexBuffer.offset;
                size -= size % elementSize;
                wgpuRenderPassEncoderSetIndexBuffer(pass, buffer->native.get(), format, graphics.indexBuffer.offset, size);
            }

            const auto& framebufferInfo = framebuffer->info;
            const auto& viewportState = graphics.viewport;
            if (!viewportState.viewports.empty())
            {
                const auto& viewport = viewportState.viewports[0];
                wgpuRenderPassEncoderSetViewport(pass, viewport.minX, viewport.minY, viewport.width(), viewport.height(),
                    viewport.minZ, viewport.maxZ);
            }
            if (pipeline->desc.renderState.rasterState.scissorEnable && !viewportState.scissorRects.empty())
            {
                auto scissor = renderScissor(viewportState.scissorRects[0], framebufferInfo);
                wgpuRenderPassEncoderSetScissorRect(pass, uint32_t(scissor.minX), uint32_t(scissor.minY),
                    uint32_t(std::max(scissor.width(), 0)), uint32_t(std::max(scissor.height(), 0)));
            }

            const auto& color = graphics.blendConstantColor;
            WGPUColor blend = { color.r, color.g, color.b, color.a };
            wgpuRenderPassEncoderSetBlendConstant(pass, &blend);
            const auto& ds = pipeline->desc.renderState.depthStencilState;
            if (ds.stencilEnable)
                wgpuRenderPassEncoderSetStencilReference(pass, ds.dynamicStencilRef ? graphics.dynamicStencilRefValue : ds.stencilRefValue);
        });
    }

    void CommandList::draw(const DrawArguments& args)
    {
        if (beginRender(false))
        {
            record("draw", [&] {
                wgpuRenderPassEncoderDraw(renderPass.get(), args.vertexCount, args.instanceCount,
                    args.startVertexLocation, args.startInstanceLocation);
            });
        }
    }

    void CommandList::drawIndexed(const DrawArguments& args)
    {
        if (beginRender(true))
        {
            record("draw indexed", [&] {
                wgpuRenderPassEncoderDrawIndexed(renderPass.get(), args.vertexCount, args.instanceCount,
                    args.startIndexLocation, int32_t(args.startVertexLocation), args.startInstanceLocation);
            });
        }
    }

    void CommandList::drawIndirectInternal(uint32_t offset, uint32_t count, bool indexed)
    {
        if (count == 0)
            return;

        auto* buffer = static_cast<Buffer*>(graphics.indirectParams);
        const uint64_t stride = indexed ? sizeof(DrawIndexedIndirectArguments) : sizeof(DrawIndirectArguments);
        if (!validIndirectRange(buffer, offset, uint64_t(count) * stride))
        {
            context->error("WebGPU indirect draw parameters are missing or out of range");
            return;
        }
        if (!beginRender(indexed))
            return;

        record("draw indirect", [&] {
            for (uint32_t drawIndex = 0; drawIndex < count; ++drawIndex)
            {
                const uint64_t drawOffset = offset + drawIndex * stride;
                if (indexed)
                    wgpuRenderPassEncoderDrawIndexedIndirect(renderPass.get(), buffer->native.get(), drawOffset);
                else
                    wgpuRenderPassEncoderDrawIndirect(renderPass.get(), buffer->native.get(), drawOffset);
            }
        });
    }

    void CommandList::drawIndirect(uint32_t offset, uint32_t count)
    {
        drawIndirectInternal(offset, count, false);
    }

    void CommandList::drawIndexedIndirect(uint32_t offset, uint32_t count)
    {
        drawIndirectInternal(offset, count, true);
    }

    void CommandList::drawIndexedIndirectCount(uint32_t paramOffset, uint32_t countOffset, uint32_t maxCount)
    {
        drawIndirectCountInternal(paramOffset, countOffset, maxCount, true);
    }

    void CommandList::drawIndirectCount(uint32_t paramOffset, uint32_t countOffset, uint32_t maxCount)
    {
        if (maxCount != 0)
            drawIndirectCountInternal(paramOffset, countOffset, maxCount, false);
    }

    void CommandList::drawIndirectCountInternal(uint32_t paramOffset, uint32_t countOffset, uint32_t maxCount, bool indexed)
    {
        if (!context->hasFeature(WGPUFeatureName(WGPUNativeFeature_MultiDrawIndirectCount)))
        {
            unsupported("GPU indirect draw counts without the native MultiDrawIndirectCount feature");
            return;
        }
        const auto* buffer = static_cast<Buffer*>(graphics.indirectParams);
        const auto* count = static_cast<Buffer*>(graphics.indirectCountBuffer);
        const size_t stride = indexed ? sizeof(DrawIndexedIndirectArguments) : sizeof(DrawIndirectArguments);
        if (!validIndirectRange(buffer, paramOffset, uint64_t(maxCount) * stride) ||
            !validIndirectRange(count, countOffset, sizeof(uint32_t)))
        {
            context->error("WebGPU indirect draw parameters or draw count are missing or out of range");
            return;
        }
        if (beginRender(indexed))
        {
            record("draw indirect count", [&] {
                if (indexed)
                    wgpuRenderPassEncoderMultiDrawIndexedIndirectCount(renderPass.get(), buffer->native.get(), paramOffset,
                        count->native.get(), countOffset, maxCount);
                else
                    wgpuRenderPassEncoderMultiDrawIndirectCount(renderPass.get(), buffer->native.get(), paramOffset,
                        count->native.get(), countOffset, maxCount);
            });
        }
    }

    void CommandList::setComputeState(const ComputeState& state)
    {
        if (!checkOpen())
            return;
        resetState();
        if (recordingFailed)
            return;

        auto* pipeline = cast<ComputePipeline>(state.pipeline, context.get());
        if (!pipeline)
        {
            context->error("WebGPU compute state requires a valid compute pipeline");
            return;
        }

        std::vector<RefCountPtr<IResource>> resources;
        resources.emplace_back(pipeline);
        if (state.indirectParams)
        {
            auto* indirect = cast<Buffer>(state.indirectParams, context.get());
            if (!hasUsage(indirect, WGPUBufferUsage_Indirect))
            {
                context->error("Invalid WebGPU compute indirect argument buffer");
                return;
            }
            resources.emplace_back(indirect);
        }

        std::vector<NativeBindGroup> groups;
        if (!prepareBindings(pipeline->desc.bindingLayouts, pipeline->bindings, state.bindings, groups, resources))
            return;

        compute = state;
        bindGroups = std::move(groups);
        stateResources = std::move(resources);
    }

    bool CommandList::beginCompute()
    {
        if (!checkOpen())
            return false;
        if (!compute.pipeline)
        {
            context->error("WebGPU dispatch requires compute state");
            return false;
        }
        if (computePass)
            return true;

        endPass();
        auto* pipeline = static_cast<ComputePipeline*>(compute.pipeline);
        if (!record("begin compute pass", [&] { computePass.reset(wgpuCommandEncoderBeginComputePass(encoder.get(), nullptr)); }))
            return false;

        for (const auto& resource : stateResources)
        {
            if (auto* buffer = dynamic_cast<Buffer*>(resource.Get()))
                track(buffer->native.get(), buffer);
        }

        auto pass = computePass.get();
        return record("set compute state", [&] {
            wgpuComputePassEncoderSetPipeline(pass, pipeline->native.get());
            for (size_t i = 0; i < bindGroups.size(); ++i)
            {
                if (bindGroups[i])
                    wgpuComputePassEncoderSetBindGroup(pass, pipeline->bindings.groups[i], bindGroups[i].get(), 0, nullptr);
            }
        });
    }

    void CommandList::dispatch(uint32_t x, uint32_t y, uint32_t z)
    {
        uint32_t maximum = context->limits.maxComputeWorkgroupsPerDimension;
        if (x > maximum || y > maximum || z > maximum)
        {
            context->error("WebGPU dispatch group count exceeds the device limit");
            return;
        }
        if (beginCompute())
        {
            record("dispatch", [&] { wgpuComputePassEncoderDispatchWorkgroups(computePass.get(), x, y, z); });
        }
    }

    void CommandList::dispatchIndirect(uint32_t offset)
    {
        const auto* buffer = static_cast<Buffer*>(compute.indirectParams);
        if (!validIndirectRange(buffer, offset, sizeof(DispatchIndirectArguments)))
        {
            context->error("WebGPU indirect dispatch parameters are missing or out of range");
            return;
        }
        if (beginCompute())
        {
            record("dispatch indirect", [&] {
                wgpuComputePassEncoderDispatchWorkgroupsIndirect(computePass.get(), buffer->native.get(), offset);
            });
        }
    }

    void CommandList::beginMarker(const char* name)
    {
        if (!checkOpen())
            return;
        if (!name)
        {
            context->error("WebGPU debug marker requires a name");
            return;
        }

        endPass();
        if (record("begin debug marker", [&] { wgpuCommandEncoderPushDebugGroup(encoder.get(), nativeString(name)); }))
            ++openMarkers;
    }

    void CommandList::endMarker()
    {
        if (!checkOpen())
            return;
        if (openMarkers == 0)
        {
            context->error("WebGPU debug marker stack is empty");
            return;
        }

        endPass();
        if (record("end debug marker", [&] { wgpuCommandEncoderPopDebugGroup(encoder.get()); }))
            --openMarkers;
    }

    void CommandList::setEnableUavBarriersForTexture(ITexture*, bool enable)
    {
        if (!enable)
            unsupported("disabling native storage texture synchronization");
    }

    void CommandList::setEnableUavBarriersForBuffer(IBuffer*, bool enable)
    {
        if (!enable)
            unsupported("disabling native storage buffer synchronization");
    }
}
