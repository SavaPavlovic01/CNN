#pragma once
#include "Tensor.hpp"

class MaxPool {

    Tensor forward(const Tensor& input) {
        return input.maxpool();
    }
};