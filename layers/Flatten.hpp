#pragma once
#include "Tensor.hpp"

class Flatten {
public:
    std::vector<size_t> input_shape;

    Tensor forward(const Tensor& input, size_t x, size_t y) {
        input_shape = input.shape;
        return Tensor({x, y}, input.data);
    }

    Tensor forward(const Tensor& input) {
        input_shape = input.shape;
        return Tensor({input.shape[0], input.numel / input.shape[0]}, input.data);
    }

    Tensor backward(const Tensor& dy) {
        return Tensor(input_shape, dy.data);
    }
};