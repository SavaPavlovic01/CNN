#include <iostream>
#include "OpenClContext.hpp"
#include <vector>
#include "Tensor.hpp"
#include "Linear.hpp"

int main() {
    Linear lin(10, 10);

    Tensor dummy_data = Tensor::randn({10, 10});

    std::vector<float> dy_data(100, 1.0f);
    Tensor dy = Tensor({10, 10}, dy_data);

    auto out = lin.forward(dummy_data);
    auto dx = lin.backward(dy);
}