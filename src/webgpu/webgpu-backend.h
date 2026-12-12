#pragma once

#include <nvrhi/webgpu.h>
#include <nvrhi/common/aftermath.h>
#include <webgpu/wgpu.h>

#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nvrhi::webgpu
{
    template<typename T, void (*Release)(T)>
    struct NativeDeleter
    {
        void operator()(std::remove_pointer_t<T>* handle) const { Release(handle); }
    };

    template<typename T, void (*Release)(T)>
    using NativeHandle = std::unique_ptr<std::remove_pointer_t<T>, NativeDeleter<T, Release>>;

    using NativeBuffer = NativeHandle<WGPUBuffer, wgpuBufferRelease>;
    using NativeTexture = NativeHandle<WGPUTexture, wgpuTextureRelease>;
    using NativeView = NativeHandle<WGPUTextureView, wgpuTextureViewRelease>;
    using NativeBindGroup = NativeHandle<WGPUBindGroup, wgpuBindGroupRelease>;
    using NativeBindGroupLayout = NativeHandle<WGPUBindGroupLayout, wgpuBindGroupLayoutRelease>;

    inline WGPUStringView nativeString(std::string_view view)
    {
        return { view.data(), view.size() };
    }

    struct Context
    {
        explicit Context(const DeviceDesc& desc);
        void error(std::string_view message) const;
        bool popScope(std::string& message);
        bool hasFeature(WGPUFeatureName feature) const { return wgpuDeviceHasFeature(device.get(), feature); }

        template<typename Operation>
        bool checked(std::string_view operation, Operation call)
        {
            std::string message;
            bool valid;
            {
                std::lock_guard lock(errorScopeMutex);
                wgpuDevicePushErrorScope(device.get(), WGPUErrorFilter_OutOfMemory);
                wgpuDevicePushErrorScope(device.get(), WGPUErrorFilter_Validation);
                call();
                valid = popScope(message);
                valid = popScope(message) && valid;
            }
            if (!valid)
                error(std::string(operation) + (message.empty() ? ": native operation failed" : ": " + message));
            return valid;
        }

        template<typename Native, typename Create>
        Native createChecked(std::string_view operation, Create create)
        {
            Native result;
            if (!checked(operation, [&] { result.reset(create()); }))
                return {};
            if (!result)
                error(std::string(operation) + ": native operation returned no object");
            return result;
        }

        NativeBuffer createBuffer(const WGPUBufferDescriptor& desc);
        void* map(WGPUBuffer buffer, CpuAccessMode access, uint64_t size);
        void unmap(WGPUBuffer buffer);

        NativeHandle<WGPUDevice, wgpuDeviceRelease> device;
        NativeHandle<WGPUQueue, wgpuQueueRelease> queue;
        IMessageCallback* errorCB;
        WGPULimits limits = WGPU_LIMITS_INIT;
        std::mutex errorScopeMutex;
        std::mutex queueMutex;
        std::unordered_map<WGPUBuffer, NativeBuffer> mappedBuffers;
    };

    template<class Impl, class Interface>
    Impl* cast(Interface* resource, const Context* context)
    {
        auto* result = dynamic_cast<Impl*>(resource);
        return result && result->context.get() == context ? result : nullptr;
    }

    WGPUTextureFormat convertFormat(Format format);
    WGPUVertexFormat convertVertexFormat(Format format);
    WGPUTextureViewDimension convertViewDimension(TextureDimension dimension);
    WGPUTextureAspect copyAspect(Format format);

    template<typename Interface, typename Desc, typename Native, void (*ReleaseNative)(Native), ObjectType Type>
    class Resource : public RefCounter<Interface>
    {
    public:
        Resource(const std::shared_ptr<Context>& context, const Desc& desc)
            : context(context), desc(desc) { }

        const Desc& getDesc() const override { return desc; }
        Object getNativeObject(ObjectType type) override { return type == Type ? native.get() : nullptr; }

        std::shared_ptr<Context> context;
        Desc desc;
        NativeHandle<Native, ReleaseNative> native;
    };

    class Buffer final : public Resource<IBuffer, BufferDesc, WGPUBuffer, wgpuBufferRelease, ObjectTypes::WebGPU_Buffer>
    {
    public:
        using Resource::Resource;
        GpuVirtualAddress getGpuVirtualAddress() const override { return 0; }
    };

    class Texture final : public Resource<ITexture, TextureDesc, WGPUTexture, wgpuTextureRelease, ObjectTypes::WebGPU_Texture>
    {
    public:
        using Resource::Resource;
        NativeView createView(Format format, TextureSubresourceSet subresources, TextureDimension dimension,
            WGPUTextureAspect aspect, WGPUTextureUsage usage = WGPUTextureUsage_None);
        Object getNativeView(ObjectType type, Format format, TextureSubresourceSet subresources,
            TextureDimension dimension, bool isReadOnlyDSV, std::optional<ComponentMapping> swizzle) override;

    private:
        std::mutex viewsMutex;
        std::vector<NativeView> nativeViews;
    };

    struct StagingSubresource
    {
        uint64_t offset;
        uint32_t rowPitch;
        uint32_t rows;
    };

    class StagingTexture final : public RefCounter<IStagingTexture>
    {
    public:
        const TextureDesc& getDesc() const override { return desc; }
        Object getNativeObject(ObjectType type) override
        {
            return type == ObjectTypes::WebGPU_Buffer ? native.get() : nullptr;
        }
        const StagingSubresource& subresource(const TextureSlice& slice) const
        {
            return subresources[size_t(slice.arraySlice) * desc.mipLevels + slice.mipLevel];
        }

        std::shared_ptr<Context> context;
        TextureDesc desc;
        CpuAccessMode access = CpuAccessMode::None;
        NativeBuffer native;
        std::vector<StagingSubresource> subresources;
    };

    using Sampler = Resource<ISampler, SamplerDesc, WGPUSampler, wgpuSamplerRelease, ObjectTypes::WebGPU_Sampler>;

    class Shader final : public Resource<IShader, ShaderDesc, WGPUShaderModule, wgpuShaderModuleRelease, ObjectTypes::WebGPU_ShaderModule>
    {
    public:
        using Resource::Resource;
        void getBytecode(const void** bytecode, size_t* size) const override;

        std::string source;
    };

    class InputLayout final : public RefCounter<IInputLayout>
    {
    public:
        uint32_t getNumAttributes() const override { return uint32_t(attributes.size()); }
        const VertexAttributeDesc* getAttributeDesc(uint32_t index) const override
        {
            return index < attributes.size() ? &attributes[index] : nullptr;
        }

        std::shared_ptr<Context> context;
        std::vector<VertexAttributeDesc> attributes;
        std::vector<std::vector<WGPUVertexAttribute>> nativeAttributes;
        std::vector<WGPUVertexBufferLayout> buffers;
    };

    class BindingLayout final : public RefCounter<IBindingLayout>
    {
    public:
        const BindingLayoutDesc* getDesc() const override { return &desc; }
        const BindlessLayoutDesc* getBindlessDesc() const override { return nullptr; }

        std::shared_ptr<Context> context;
        BindingLayoutDesc desc;
        std::vector<uint32_t> nativeBindings;
    };

    class BindingSet final : public RefCounter<IBindingSet>
    {
    public:
        const BindingSetDesc* getDesc() const override { return &desc; }
        IBindingLayout* getLayout() const override { return layout.Get(); }
        NativeBindGroup materialize(WGPUBindGroupLayout nativeLayout) const;

        std::shared_ptr<Context> context;
        RefCountPtr<BindingLayout> layout;
        BindingSetDesc desc;
        std::vector<RefCountPtr<IResource>> resources;
        std::vector<NativeView> views;
        std::vector<WGPUBindGroupEntry> entries;
    };

    struct PipelineBindings
    {
        bool initialize(Context& context, const BindingLayoutVector& layouts);
        std::vector<uint32_t> groups;
        std::vector<NativeBindGroupLayout> nativeLayouts;
    };

    class ComputePipeline final : public Resource<IComputePipeline, ComputePipelineDesc, WGPUComputePipeline,
        wgpuComputePipelineRelease, ObjectTypes::WebGPU_ComputePipeline>
    {
    public:
        using Resource::Resource;
        PipelineBindings bindings;
    };

    class GraphicsPipeline final : public Resource<IGraphicsPipeline, GraphicsPipelineDesc, WGPURenderPipeline,
        wgpuRenderPipelineRelease, ObjectTypes::WebGPU_RenderPipeline>
    {
    public:
        using Resource::Resource;
        const FramebufferInfo& getFramebufferInfo() const override { return framebufferInfo; }

        FramebufferInfo framebufferInfo;
        PipelineBindings bindings;
        PipelineBindings strip16Bindings;
        PipelineBindings strip32Bindings;
        NativeHandle<WGPURenderPipeline, wgpuRenderPipelineRelease> strip16;
        NativeHandle<WGPURenderPipeline, wgpuRenderPipelineRelease> strip32;
    };

    class Framebuffer final : public RefCounter<IFramebuffer>
    {
    public:
        const FramebufferDesc& getDesc() const override { return desc; }
        const FramebufferInfoEx& getFramebufferInfo() const override { return info; }

        std::shared_ptr<Context> context;
        FramebufferDesc desc;
        FramebufferInfoEx info;
        bool hasAttachmentOps = false;
        std::vector<TextureHandle> textures;
        std::vector<NativeView> colorViews;
        std::vector<NativeView> resolveViews;
        NativeView depthView;
    };

    class EventQuery final : public RefCounter<IEventQuery>
    {
    public:
        std::shared_ptr<Context> context;
        std::shared_ptr<std::atomic<WGPUQueueWorkDoneStatus>> completion;
    };

    class Device;

    class CommandList final : public RefCounter<ICommandList>
    {
    public:
        CommandList(Device* device, const CommandListParameters& desc);
        ~CommandList() override;
        void open() override;
        void close() override;
        void clearState() override;

        void clearTextureFloat(ITexture* texture, TextureSubresourceSet subresources, const Color& color) override;
        void clearTextureUInt(ITexture* texture, TextureSubresourceSet subresources, uint32_t color) override;
        void clearDepthStencilTexture(ITexture* texture, TextureSubresourceSet subresources,
            bool clearDepth, float depth, bool clearStencil, uint8_t stencil) override;
        void copyTexture(ITexture* dest, const TextureSlice& destSlice, ITexture* src, const TextureSlice& srcSlice) override;
        void copyTexture(IStagingTexture* dest, const TextureSlice& destSlice, ITexture* src, const TextureSlice& srcSlice) override;
        void copyTexture(ITexture* dest, const TextureSlice& destSlice, IStagingTexture* src, const TextureSlice& srcSlice) override;
        void writeTexture(ITexture* dest, uint32_t arraySlice, uint32_t mipLevel, const void* data, size_t rowPitch, size_t depthPitch) override;
        void resolveTexture(ITexture* dest, const TextureSubresourceSet& destSubresources, ITexture* src,
            const TextureSubresourceSet& srcSubresources) override;
        void writeBuffer(IBuffer* buffer, const void* data, size_t size, uint64_t offset) override;
        void clearBufferUInt(IBuffer* buffer, uint32_t value) override;
        void copyBuffer(IBuffer* dest, uint64_t destOffset, IBuffer* src, uint64_t srcOffset, uint64_t size) override;

        void setGraphicsState(const GraphicsState& state) override;
        void draw(const DrawArguments& args) override;
        void drawIndexed(const DrawArguments& args) override;
        void drawIndirect(uint32_t offset, uint32_t count) override;
        void drawIndexedIndirect(uint32_t offset, uint32_t count) override;
        void drawIndexedIndirectCount(uint32_t paramOffset, uint32_t countOffset, uint32_t maxCount) override;
        void drawIndirectCount(uint32_t paramOffset, uint32_t countOffset, uint32_t maxCount) override;
        void setComputeState(const ComputeState& state) override;
        void dispatch(uint32_t x, uint32_t y, uint32_t z) override;
        void dispatchIndirect(uint32_t offset) override;

        void beginMarker(const char* name) override;
        void endMarker() override;
        void setEnableAutomaticBarriers(bool) override { }
        void setResourceStatesForBindingSet(IBindingSet*) override { }
        void setEnableUavBarriersForTexture(ITexture*, bool enable) override;
        void setEnableUavBarriersForBuffer(IBuffer*, bool enable) override;
        void beginTrackingTextureState(ITexture*, TextureSubresourceSet, ResourceStates) override { }
        void beginTrackingBufferState(IBuffer*, ResourceStates) override { }
        void setTextureState(ITexture*, TextureSubresourceSet, ResourceStates) override { }
        void setBufferState(IBuffer*, ResourceStates) override { }
        void setPermanentTextureState(ITexture*, ResourceStates) override { }
        void setPermanentBufferState(IBuffer*, ResourceStates) override { }
        void commitBarriers() override { }
        ResourceStates getTextureSubresourceState(ITexture*, ArraySlice, MipLevel) override { return ResourceStates::Common; }
        ResourceStates getBufferState(IBuffer*) override { return ResourceStates::Common; }
        IDevice* getDevice() override;
        const CommandListParameters& getDesc() override { return desc; }
        CommandListMemoryUsage getInternalMemoryUsage() const override { return memoryUsage; }

        void setPushConstants(const void*, size_t) override { unsupported("setPushConstants"); }
        void clearSamplerFeedbackTexture(ISamplerFeedbackTexture*) override { unsupported("clearSamplerFeedbackTexture"); }
        void decodeSamplerFeedbackTexture(IBuffer*, ISamplerFeedbackTexture*, Format) override { unsupported("decodeSamplerFeedbackTexture"); }
        void setSamplerFeedbackTextureState(ISamplerFeedbackTexture*, ResourceStates) override { unsupported("setSamplerFeedbackTextureState"); }
        void setMeshletState(const MeshletState&) override { unsupported("setMeshletState"); }
        void dispatchMesh(uint32_t, uint32_t, uint32_t) override { unsupported("dispatchMesh"); }
        void dispatchMeshIndirect(uint32_t, uint32_t) override { unsupported("dispatchMeshIndirect"); }
        void dispatchMeshIndirectCount(uint32_t, uint32_t, uint32_t) override { unsupported("dispatchMeshIndirectCount"); }
        void setRayTracingState(const rt::State&) override { unsupported("setRayTracingState"); }
        void dispatchRays(const rt::DispatchRaysArguments&) override { unsupported("dispatchRays"); }
        void buildOpacityMicromap(rt::IOpacityMicromap*, const rt::OpacityMicromapDesc&) override { unsupported("buildOpacityMicromap"); }
        void buildBottomLevelAccelStruct(rt::IAccelStruct*, const rt::GeometryDesc*, size_t, rt::AccelStructBuildFlags) override { unsupported("buildBottomLevelAccelStruct"); }
        void compactBottomLevelAccelStructs() override { unsupported("compactBottomLevelAccelStructs"); }
        void copyRaytracingAccelerationStructure(rt::IAccelStruct*, rt::IAccelStruct*) override { unsupported("copyRaytracingAccelerationStructure"); }
        void buildTopLevelAccelStruct(rt::IAccelStruct*, const rt::InstanceDesc*, size_t, rt::AccelStructBuildFlags) override { unsupported("buildTopLevelAccelStruct"); }
        void buildTopLevelAccelStructFromBuffer(rt::IAccelStruct*, IBuffer*, uint64_t, size_t, rt::AccelStructBuildFlags) override { unsupported("buildTopLevelAccelStructFromBuffer"); }
        void executeMultiIndirectClusterOperation(const rt::cluster::OperationDesc&) override { unsupported("executeMultiIndirectClusterOperation"); }
        void convertCoopVecMatrices(const coopvec::ConvertMatrixLayoutDesc*, size_t) override { unsupported("convertCoopVecMatrices"); }
        void beginTimerQuery(ITimerQuery*) override { unsupported("beginTimerQuery"); }
        void endTimerQuery(ITimerQuery*) override { unsupported("endTimerQuery"); }
        void setAccelStructState(rt::IAccelStruct*, ResourceStates) override { unsupported("setAccelStructState"); }

        std::shared_ptr<Context> context;

    private:
        friend class Device;
        void unsupported(std::string_view operation) const;
        template<typename Operation>
        bool record(std::string_view operation, Operation call)
        {
            if (recordingFailed)
                return false;
            if (context->checked(operation, call))
                return true;
            recordingFailed = true;
            return false;
        }
        bool checkOpen() const;
        void endPass();
        void resetState();
        bool beginRender(bool indexed);
        bool beginCompute();
        bool prepareBindings(const BindingLayoutVector& layouts, const PipelineBindings& pipelineBindings,
            const BindingSetVector& bindingSets, std::vector<NativeBindGroup>& groups,
            std::vector<RefCountPtr<IResource>>& resources);
        void track(WGPUBuffer buffer, IResource* resource);
        void clearColor(ITexture* texture, TextureSubresourceSet subresources, WGPUColor color, bool integer);
        void copyStaging(IStagingTexture* staging, const TextureSlice& stagingSlice, ITexture* texture,
            const TextureSlice& textureSlice, CpuAccessMode direction);
        void drawIndirectInternal(uint32_t offset, uint32_t count, bool indexed);
        void drawIndirectCountInternal(uint32_t paramOffset, uint32_t countOffset, uint32_t maxCount, bool indexed);

        DeviceHandle device;
        CommandListParameters desc;
        NativeHandle<WGPUCommandEncoder, wgpuCommandEncoderRelease> encoder;
        NativeHandle<WGPUCommandBuffer, wgpuCommandBufferRelease> commandBuffer;
        NativeHandle<WGPURenderPassEncoder, wgpuRenderPassEncoderRelease> renderPass;
        NativeHandle<WGPUComputePassEncoder, wgpuComputePassEncoderRelease> computePass;
        FramebufferHandle lastRenderFramebuffer;
        GraphicsState graphics;
        ComputeState compute;
        std::vector<NativeBindGroup> bindGroups;
        std::vector<RefCountPtr<IResource>> stateResources;
        std::vector<std::pair<WGPUBuffer, RefCountPtr<IResource>>> mappedBuffers;
        CommandListMemoryUsage memoryUsage;
        uint32_t openMarkers = 0;
        bool recordingFailed = false;
    };

    class Device final : public RefCounter<IDevice>
    {
    public:
        explicit Device(const DeviceDesc& desc);
        Object getNativeObject(ObjectType type) override;
        Object getNativeQueue(ObjectType type, CommandQueue queue) override;
        GraphicsAPI getGraphicsAPI() override { return GraphicsAPI::WEBGPU; }
        IMessageCallback* getMessageCallback() override { return context->errorCB; }
        bool isAftermathEnabled() override { return false; }
        AftermathCrashDumpHelper& getAftermathCrashDumpHelper() override { return aftermath; }

        TextureHandle createTexture(const TextureDesc& desc) override;
        TextureHandle createHandleForNativeTexture(ObjectType type, Object texture, const TextureDesc& desc) override;
        StagingTextureHandle createStagingTexture(const TextureDesc& desc, CpuAccessMode access) override;
        void* mapStagingTexture(IStagingTexture* texture, const TextureSlice& slice, CpuAccessMode access, size_t* rowPitch) override;
        void unmapStagingTexture(IStagingTexture* texture) override;
        BufferHandle createBuffer(const BufferDesc& desc) override;
        BufferHandle createHandleForNativeBuffer(ObjectType type, Object buffer, const BufferDesc& desc) override;
        void* mapBuffer(IBuffer* buffer, CpuAccessMode access) override;
        void unmapBuffer(IBuffer* buffer) override;
        FormatSupport queryFormatSupport(Format format) override;
        bool queryFeatureSupport(Feature feature, void*, size_t) override;
        ShaderHandle createShader(const ShaderDesc& desc, const void* binary, size_t size) override;
        SamplerHandle createSampler(const SamplerDesc& desc) override;
        InputLayoutHandle createInputLayout(const VertexAttributeDesc* attributes, uint32_t count) override;
        FramebufferHandle createFramebuffer(const FramebufferDesc& desc) override;
        GraphicsPipelineHandle createGraphicsPipeline(const GraphicsPipelineDesc& desc, const FramebufferInfo& fb) override;
        GraphicsPipelineHandle createGraphicsPipeline(const GraphicsPipelineDesc& desc, IFramebuffer* fb) override;
        ComputePipelineHandle createComputePipeline(const ComputePipelineDesc& desc) override;
        BindingLayoutHandle createBindingLayout(const BindingLayoutDesc& desc) override;
        BindingSetHandle createBindingSet(const BindingSetDesc& desc, IBindingLayout* layout) override;

        CommandListHandle createCommandList(const CommandListParameters& desc) override;
        uint64_t executeCommandLists(ICommandList* const* lists, size_t count, CommandQueue queue) override;
        void queueWaitForCommandList(CommandQueue waitQueue, CommandQueue executionQueue, uint64_t instance) override;
        bool waitForIdle() override;
        void runGarbageCollection() override;
        EventQueryHandle createEventQuery() override;
        void setEventQuery(IEventQuery* query, CommandQueue queue) override;
        bool pollEventQuery(IEventQuery* query) override;
        void waitEventQuery(IEventQuery* query) override;
        void resetEventQuery(IEventQuery* query) override;

        HeapHandle createHeap(const HeapDesc&) override { return unsupported("createHeap"); }
        MemoryRequirements getTextureMemoryRequirements(ITexture*) override { return unsupported("getTextureMemoryRequirements"); }
        bool bindTextureMemory(ITexture*, IHeap*, uint64_t) override { return unsupported("bindTextureMemory"); }
        void getTextureTiling(ITexture*, uint32_t*, PackedMipDesc*, TileShape*, uint32_t*, SubresourceTiling*) override { unsupported("getTextureTiling"); }
        void updateTextureTileMappings(ITexture*, const TextureTilesMapping*, uint32_t, CommandQueue) override { unsupported("updateTextureTileMappings"); }
        SamplerFeedbackTextureHandle createSamplerFeedbackTexture(ITexture*, const SamplerFeedbackTextureDesc&) override { return unsupported("createSamplerFeedbackTexture"); }
        SamplerFeedbackTextureHandle createSamplerFeedbackForNativeTexture(ObjectType, Object, ITexture*) override { return unsupported("createSamplerFeedbackForNativeTexture"); }
        MemoryRequirements getBufferMemoryRequirements(IBuffer*) override { return unsupported("getBufferMemoryRequirements"); }
        bool bindBufferMemory(IBuffer*, IHeap*, uint64_t) override { return unsupported("bindBufferMemory"); }
        bool queryTopLevelAccelStructPrebuildInfo(const rt::AccelStructDesc&, uint32_t, rt::AccelStructPrebuildInfo&) override { return unsupported("queryTopLevelAccelStructPrebuildInfo"); }
        ShaderHandle createShaderSpecialization(IShader*, const ShaderSpecialization*, uint32_t) override { return unsupported("createShaderSpecialization"); }
        ShaderLibraryHandle createShaderLibrary(const void*, size_t) override { return unsupported("createShaderLibrary"); }
        TimerQueryHandle createTimerQuery() override { return unsupported("createTimerQuery"); }
        bool pollTimerQuery(ITimerQuery*) override { return unsupported("pollTimerQuery"); }
        float getTimerQueryTime(ITimerQuery*) override { return unsupported("getTimerQueryTime"); }
        void resetTimerQuery(ITimerQuery*) override { unsupported("resetTimerQuery"); }
        MeshletPipelineHandle createMeshletPipeline(const MeshletPipelineDesc&, const FramebufferInfo&) override { return unsupported("createMeshletPipeline"); }
        MeshletPipelineHandle createMeshletPipeline(const MeshletPipelineDesc&, IFramebuffer*) override { return unsupported("createMeshletPipeline"); }
        rt::PipelineHandle createRayTracingPipeline(const rt::PipelineDesc&) override { return unsupported("createRayTracingPipeline"); }
        BindingLayoutHandle createBindlessLayout(const BindlessLayoutDesc&) override { return unsupported("createBindlessLayout"); }
        DescriptorTableHandle createDescriptorTable(IBindingLayout*) override { return unsupported("createDescriptorTable"); }
        void resizeDescriptorTable(IDescriptorTable*, uint32_t, bool) override { unsupported("resizeDescriptorTable"); }
        bool writeDescriptorTable(IDescriptorTable*, const BindingSetItem&) override { return unsupported("writeDescriptorTable"); }
        rt::OpacityMicromapHandle createOpacityMicromap(const rt::OpacityMicromapDesc&) override { return unsupported("createOpacityMicromap"); }
        rt::AccelStructHandle createAccelStruct(const rt::AccelStructDesc&) override { return unsupported("createAccelStruct"); }
        MemoryRequirements getAccelStructMemoryRequirements(rt::IAccelStruct*) override { return unsupported("getAccelStructMemoryRequirements"); }
        rt::cluster::OperationSizeInfo getClusterOperationSizeInfo(const rt::cluster::OperationParams&) override { return unsupported("getClusterOperationSizeInfo"); }
        bool bindAccelStructMemory(rt::IAccelStruct*, IHeap*, uint64_t) override { return unsupported("bindAccelStructMemory"); }
        CommandListLifetimeTrackerHandle createCommandListLifetimeTracker(CommandQueue) override { return unsupported("createCommandListLifetimeTracker"); }
        coopvec::DeviceFeatures queryCoopVecFeatures() override { return {}; }
        coopvec::MatMulFormatSupport queryCoopVecMatMulFormatSupport(const coopvec::MatMulFormatCombo&) override { return {}; }
        coopvec::TrainingFormatSupport queryCoopVecTrainingFormatSupport(coopvec::DataType) override { return {}; }
        size_t getCoopVecMatrixSize(coopvec::DataType, coopvec::MatrixLayout, int, int) override { return unsupported("getCoopVecMatrixSize"); }

        std::shared_ptr<Context> context;

    private:
        struct Unsupported
        {
            template<typename T> operator T() const { return T{}; }
        };
        Unsupported unsupported(std::string_view operation) const;
        AftermathCrashDumpHelper aftermath;
        WGPUSubmissionIndex lastSubmission = 0;
    };

    bool resolveSlice(const TextureDesc& desc, const TextureSlice& requested, TextureSlice& resolved);
    WGPUTextureDimension textureDimension(TextureDimension dimension);
    uint64_t align(uint64_t value, uint64_t alignment);
}
