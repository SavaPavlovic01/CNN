#include <iostream>
#include "OpenClContext.hpp"
#include <vector>
#include "Tensor.hpp"
#include "networks.hpp"


int main() {
    Tensor test = Tensor::randn({1, 1, 4, 4});
    auto test_data = test.get_data();
    for(int i{0}; i < 4; i++) {
        for(int j{0}; j < 4; j++) {
            printf("%f ", test_data[i * 4 + j]);
        }
        printf("\n");
    }

    auto res = test.maxpool();
    res.dump_value();
}