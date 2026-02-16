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

    Tensor test({2, 3}, {1, 2, 3, 4, 5, 6});
    auto test_res = test.sum_cols();
    auto test_data = test_res.get_data();
    for(int i{0}; i < 3; i++ ) {
        printf("%f\n", test_data[i]);
    }
}