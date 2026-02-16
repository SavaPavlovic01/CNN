#include <iostream>
#include "OpenClContext.hpp"
#include <vector>
#include "Tensor.hpp"

int main() {
    Tensor t = Tensor::randn({3, 3}, 53);

    auto data = t.get_data();

    for(int i{0}; i < 9; i++) {
        std::cout<< data[i] << std::endl;
    }
}