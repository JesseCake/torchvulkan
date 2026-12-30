#pragma once
#include <volk.h>
#include <memory>
#include <vector>

struct DeviceContext;
struct OpInfo;

class DAGDispatcher
{
public:
    explicit DAGDispatcher(DeviceContext* device) : device(device) {}
    struct Submitted {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
    };

    // records and submits the batch without waiting for it. span: a pool of two timestamp queries to write before the
    // batch's first op and after its last
    Submitted dispatch(const std::vector<std::unique_ptr<OpInfo>>& operations, VkQueryPool span = VK_NULL_HANDLE);
    // waits for a submitted batch and recycles its command buffer and fence
    void wait(const Submitted& submitted);
    // whether a submitted batch has finished, without waiting
    bool done(const Submitted& submitted);

private:
    DeviceContext* device = nullptr;

    void recordOp(VkCommandBuffer cmd, const OpInfo* op);
    void recordCompute(VkCommandBuffer cmd, const OpInfo* op);
    void recordCopy(VkCommandBuffer cmd, const OpInfo* op);
    void recordBarrier(VkCommandBuffer cmd);
    void recordHostBarrier(VkCommandBuffer cmd);
};
