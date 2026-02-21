#pragma once
#include "Tensor.hpp"

class Conv2d {
public:

    Tensor kernels; 
    Tensor bias;
    Tensor input;
    size_t kernel_size;

    Conv2d(size_t in_channels, size_t out_channels, size_t kernel_size): kernel_size(kernel_size) {
        kernels = Tensor::randn({in_channels, out_channels, kernel_size, kernel_size});
        bias = Tensor::zeros({out_channels});
    }

    Conv2d(Tensor kernel_tensor, size_t kernel_size): kernels(kernel_tensor), kernel_size(kernel_size) {
        bias = Tensor::zeros({kernels.shape[0]});
    }

    Tensor forward(const Tensor& input) {
        this->input = input;
        return input.conv2d(kernels, bias, kernel_size);
    }

    void dump_grads() {
        printf("==================================================\n");
        printf("weights grad\n");
        kernels.dump_grad();  
        printf("==================================================\n");

        printf("==================================================\n");
        printf("bias grad\n");
        bias.dump_grad();
        printf("==================================================\n");
    }

    const Tensor backward(const Tensor& dy) {
        auto& context = OpenCLContext::get();

        size_t out_height = input.shape[2] - kernel_size + 1;
        size_t out_width = input.shape[3] - kernel_size + 1;

        auto kern = context.get_kernel_by_name("conv2d_backward_bias_naive").value();
        auto db = context.allocateBuffer(kernels.shape[0] * sizeof(float));
        context.setArgs(kern, dy.data, db, input.shape[0], kernels.shape[0], out_height, out_width);
        context.runKernel(kern, {bias.shape[0]});
        bias.grad = db;

        auto dw = context.allocateBuffer(kernels.numel * sizeof(float));
        auto w_kern = context.get_kernel_by_name("conv2d_backward_weight_naive").value();
        context.setArgs(w_kern, input.data, dy.data, dw, input.shape[0], input.shape[1], input.shape[2], input.shape[3], bias.shape[0], out_height, out_width, kernel_size);
        context.runKernel(w_kern, {kernels.shape[0], kernels.shape[1], kernels.shape[2] * kernels.shape[3]});
        kernels.grad = dw;

        printf("starting with input\n");
        auto x_kern = context.get_kernel_by_name("conv2d_backward_input_naive").value();
        auto dx = context.allocateBuffer(input.numel * sizeof(float));
        printf("allocated buffer\n");
        context.setArgs(x_kern, dy.data, kernels.data, dx, input.shape[0], input.shape[1], input.shape[2], input.shape[3], bias.shape[0], out_height, out_width, kernel_size);
        printf("set args\n");
        context.runKernel(x_kern, {input.shape[0], input.shape[1], input.shape[2] * input.shape[3]});
        printf("done\n");
        return Tensor(input.shape, dx);
        
    }
};