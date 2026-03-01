#pragma once
#include "Tensor.hpp"

class ConvIm2Col {
public:
    size_t kernel_size;
    Tensor weights;

    ConvIm2Col(size_t in_channels, size_t out_channels, size_t kernel_size): kernel_size(kernel_size) {
        weights = Tensor::zeros({in_channels, out_channels, kernel_size, kernel_size});
    }

    Tensor forward(const Tensor& input) {
        return input.im2colConv(weights);
    }

};