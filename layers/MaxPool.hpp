#pragma once
#include "Tensor.hpp"

class MaxPool {
public:
    std::vector<size_t> input_shape;
    cl_mem argmax;

    Tensor forward(const Tensor& input) {
        input_shape = input.shape;
        Tensor ret = input.maxpool();
        argmax = ret.aux_data;
        return ret;
    }

    Tensor backward(const Tensor& dy) {
        auto& context = OpenCLContext::get();
        auto kernel = context.get_kernel_by_name("maxpool2d_backward_naive").value();

        size_t size = input_shape[0] * input_shape[1] * input_shape[2] * input_shape[3];
        auto buf = context.allocateBuffer(size * sizeof(float));
        context.setArgs(kernel, dy.data, buf, argmax, size, dy.numel);
        context.runKernel(kernel, {size});
        return Tensor(input_shape, buf);
    }
};