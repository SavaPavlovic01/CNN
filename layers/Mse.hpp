#pragma once
#include "Tensor.hpp"

class MSE {
public:

    Tensor preds;
    Tensor targets;

    // TODO: really bad, but works
    float forward(const Tensor& p, const Tensor& t) {
        preds = p;
        targets = t;

        auto& context = OpenCLContext::get(); 

        size_t size = p.numel;

        cl_mem temp_buffer = context.allocateBuffer(size * sizeof(float));

        auto kernel = context.get_kernel_by_name("mse_naive").value();

        clSetKernelArg(kernel, 0, sizeof(cl_mem), &preds.data);
        clSetKernelArg(kernel, 1, sizeof(cl_mem), &targets.data);
        clSetKernelArg(kernel, 2, sizeof(cl_mem), &temp_buffer);
        clSetKernelArg(kernel, 3, sizeof(size_t), &size);

        context.runKernel(kernel, {size});

        std::vector<float> buff(size);
        context.readGpuBuffer(temp_buffer, size * sizeof(float), buff.data());
        float sum = 0.0f;
        for(auto& val : buff) sum += val;
        return sum / size;
    }

    Tensor backward() {
        auto& ctx = OpenCLContext::get();
        auto kernel = ctx.get_kernel_by_name("mse_backward");

        size_t size = preds.numel;
        float scale = 2.0f / size;

        cl_mem grad_buf = ctx.allocateBuffer(size * sizeof(float));

        clSetKernelArg(kernel.value(), 0, sizeof(cl_mem), &preds.data);
        clSetKernelArg(kernel.value(), 1, sizeof(cl_mem), &targets.data);
        clSetKernelArg(kernel.value(), 2, sizeof(cl_mem), &grad_buf);
        clSetKernelArg(kernel.value(), 3, sizeof(size_t), &size);
        clSetKernelArg(kernel.value(), 4, sizeof(float), &scale);

        ctx.runKernel(kernel.value(), { (size_t)size });

        return Tensor(preds.shape, grad_buf);
    }
};