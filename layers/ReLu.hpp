#pragma once
#include "Tensor.hpp"

class ReLu {
public:

    Tensor input;

    Tensor forward(const Tensor& x){
        input = x;
        return x.relu();
    }

    Tensor backward(const Tensor& grad_out) {
        auto& ctx = OpenCLContext::get();
        auto kernel = ctx.get_kernel_by_name("relu_backwards");

        cl_mem grad_in_buf = ctx.allocateBuffer(input.numel * sizeof(float));

        clSetKernelArg(kernel.value(), 0, sizeof(cl_mem), &input.data);
        clSetKernelArg(kernel.value(), 1, sizeof(cl_mem), &grad_out.data);
        clSetKernelArg(kernel.value(), 2, sizeof(cl_mem), &grad_in_buf);

        size_t size = input.numel;
        clSetKernelArg(kernel.value(), 3, sizeof(size_t), &size);

        ctx.runKernel(kernel.value(), {size});

        return Tensor(input.shape, grad_in_buf);
    }
};