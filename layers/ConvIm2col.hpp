#pragma once
#include "Tensor.hpp"

class ConvIm2Col {
public:
    size_t kernel_size;
    Tensor weights;
    Tensor input_cache;

    ConvIm2Col(size_t in_channels, size_t out_channels, size_t kernel_size): kernel_size(kernel_size) {
        weights = Tensor::zeros({in_channels, out_channels, kernel_size, kernel_size});
    }

    Tensor forward(const Tensor& input) {
        input_cache = input;
        return input.im2colConv(weights);
    }

    Tensor backward(const Tensor& dy) {
        size_t padding = 1;
        size_t stride = 1;
        auto& context = OpenCLContext::get();
        auto weigh_grad_kernel = context.get_kernel_by_name("conv2d_backward_weight_batch").value();
        auto weight_grad = context.allocateBuffer(weights.numel * sizeof(float));

        size_t output_h = (input_cache.shape[2] + 2 * padding - weights.shape[2]) / stride + 1;
        size_t output_w = (input_cache.shape[3] + 2* padding - weights.shape[2]) / stride + 1;

        context.setArgs(weigh_grad_kernel, input_cache.data, weight_grad, input_cache.shape[0],
             input_cache.shape[1], input_cache.shape[2], input_cache.shape[3],
             weights.shape[0], weights.shape[2], weights.shape[3], output_h, output_w, stride, padding);

        context.runKernel(weigh_grad_kernel, {weights.shape[0], weights.shape[1], weights.shape[2] * weights.shape[3]});

        weights.grad = weight_grad;

        auto output_grad_kernel = context.get_kernel_by_name("conv2d_backward_input_batch").value();
        auto output_grad = context.allocateBuffer(input_cache.shape[0] * weights.shape[0] * output_h * input_cache.shape[0] * output_w * sizeof(float));
        context.setArgs(output_grad_kernel, dy.data, weights.data, output_grad, input_cache.shape[0],
            input_cache.shape[1], input_cache.shape[2], input_cache.shape[3], weights.shape[0],
            weights.shape[2], weights.shape[3], output_h, output_w, stride, padding);
        
        context.runKernel(output_grad_kernel, {input_cache.shape[3], input_cache.shape[2], input_cache.shape[1] * input_cache.shape[0]});

        return Tensor({input_cache.shape[0], weights.shape[0], output_h, input_cache.shape[0] * output_w}, output_grad);
    }

};