#include <iostream>
#include "OpenClContext.hpp"
#include <vector>

int main() {
    auto& context = OpenCLContext::get();
    std::vector<int> a{1, 2, 3, 4, 5};
    std::vector<int> b{6, 7, 8, 9, 10};

    cl_mem a_buf = context.allocateBuffer(a.size() * sizeof(int), CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR, a.data());
    cl_mem b_buf = context.allocateBuffer(b.size() * sizeof(int), CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR, b.data());
    cl_mem dest_buf = context.allocateBuffer(a.size() * sizeof(int));

    auto kernel = context.get_kernel_by_name("vecAdd");
    clSetKernelArg(kernel.value(), 0, sizeof(cl_mem), &a_buf);
    clSetKernelArg(kernel.value(), 1, sizeof(cl_mem), &b_buf);
    clSetKernelArg(kernel.value(), 2, sizeof(cl_mem), &dest_buf);

    context.runKernel(kernel.value(), {a.size()});

    int dest[5];
    context.readGpuBuffer(dest_buf, a.size() * sizeof(int), dest);
    for(int i{0}; i < 5; i++) std::cout<< dest[i] << std::endl;
    return 0;
}