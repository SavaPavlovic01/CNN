#pragma once
#include "Tensor.hpp"

class Conv2d {
public:

    Tensor kernels; 
    Tensor bias;
    size_t kernel_size;

    Conv2d(size_t in_channels, size_t out_channels, size_t kernel_size): kernel_size(kernel_size) {
        kernels = Tensor::randn({in_channels, out_channels, kernel_size, kernel_size});
        bias = Tensor::zeros({out_channels});
    }

    Conv2d(Tensor kernel_tensor, size_t kernel_size): kernels(kernel_tensor), kernel_size(kernel_size) {
        bias = Tensor::zeros({kernels.shape[1]});
    }

    Tensor forward(const Tensor& input) {
        return input.conv2d(kernels, bias, kernel_size);
    }
};