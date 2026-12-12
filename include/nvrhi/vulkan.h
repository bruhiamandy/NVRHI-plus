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

#pragma once

#include <vulkan/vulkan.h>
#include <nvrhi/nvrhi.h>

namespace nvrhi 
{
    namespace ObjectTypes
    {
        constexpr ObjectType Nvrhi_VK_Device = 0x00030101;
    };
}

namespace nvrhi::vulkan
{
    struct CalibratedTimestamps
    {
        uint64_t deviceTicks = 0;
        uint64_t hostTicks = 0;
        uint64_t maxDeviationNanoseconds = 0;
        double deviceTickPeriodNanoseconds = 0.0;
        VkTimeDomainKHR hostTimeDomain = VK_TIME_DOMAIN_MAX_ENUM_KHR;
    };

    class IDevice : public nvrhi::IDevice
    {
    public:
        // Additional Vulkan-specific public methods
        virtual VkSemaphore getQueueSemaphore(CommandQueue queue) = 0;
        virtual void queueWaitForSemaphore(CommandQueue waitQueue, VkSemaphore semaphore, uint64_t value) = 0;
        virtual void queueSignalSemaphore(CommandQueue executionQueue, VkSemaphore semaphore, uint64_t value) = 0;
        virtual uint64_t queueGetCompletedInstance(CommandQueue queue) = 0;

        // Exports the current driver cache. On failure, leaves data unchanged.
        virtual bool getPipelineCacheData(std::vector<uint8_t>& data) { (void)data; return false; }

        // Captures correlated native clock ticks. The selected host time domain determines the host tick units.
        // Requires VK_KHR_calibrated_timestamps or VK_EXT_calibrated_timestamps. On failure, leaves data unchanged.
        virtual bool getCalibratedTimestamps(CalibratedTimestamps& data) { (void)data; return false; }
    };

    typedef RefCountPtr<IDevice> DeviceHandle;

    struct DeviceDesc
    {
        IMessageCallback* errorCB = nullptr;

        VkInstance instance;
        VkPhysicalDevice physicalDevice;
        VkDevice device;

        // any of the queues can be null if this context doesn't intend to use them
        VkQueue graphicsQueue;
        int graphicsQueueIndex = -1;
        VkQueue transferQueue;
        int transferQueueIndex = -1;
        VkQueue computeQueue;
        int computeQueueIndex = -1;

        VkAllocationCallbacks *allocationCallbacks = nullptr;

        const char **instanceExtensions = nullptr;
        size_t numInstanceExtensions = 0;
        
        const char **deviceExtensions = nullptr;
        size_t numDeviceExtensions = 0;

        uint32_t maxTimerQueries = 256;

        // Indicates if bufferDeviceAddress was enabled at device creation time.
        // Wrappers targeting Vulkan 1.4 or newer must set this explicitly to use buffer addresses.
        bool bufferDeviceAddressSupported = false;
        // Indicates if VkPhysicalDeviceVulkan12Features::descriptorBindingUniformBufferUpdateAfterBind was set to
        // 'true' at device creation time. Without it, ConstantBuffer entries of a bindless layout do not get
        // UPDATE_AFTER_BIND. The other descriptorBinding*UpdateAfterBind features are required by bindless layouts.
        bool descriptorBindingUniformBufferUpdateAfterBind = false;
        bool aftermathEnabled = false;
        bool logBufferLifetime = false;

        std::string vulkanLibraryName; // if empty, use default

        // The effective core API version of the wrapped device, limited by the instance API version.
        // NVRHI queues require timelineSemaphore. Framebuffer rendering and resource barriers require
        // dynamicRendering and synchronization2, respectively.
        uint32_t apiVersion = VK_API_VERSION_1_3;
        // Declared enablement selects vkQueueSubmit2 and vkGetDeviceBufferMemoryRequirements.
        bool synchronization2Enabled = false;
        bool maintenance4Enabled = false;
        // Vulkan 1.4 callers using ray tracing spheres or linear swept spheres declare maintenance5
        // to allow these primitives in ray tracing pipelines.
        bool maintenance5Enabled = false;

        // Optional data from getPipelineCacheData. Keep the bytes valid through createDevice.
        const void* pipelineCacheData = nullptr;
        size_t pipelineCacheDataSize = 0;

        // Declare the enabled VkPhysicalDeviceVulkan12Features::drawIndirectCount feature.
        bool drawIndirectCountSupported = false;
    };

    NVRHI_API DeviceHandle createDevice(const DeviceDesc& desc);
   
    NVRHI_API VkFormat convertFormat(nvrhi::Format format);

    NVRHI_API const char* resultToString(VkResult result);
}
