#include <iostream>
#include "OpenClContext.hpp"
#include <vector>
#include "Tensor.hpp"
#include "networks.hpp"


int main() {
    //dot_center();
    Tensor image = Tensor::fill({1, 1, 9, 9}, 5.0f);
    Tensor w = Tensor::fill({1, 1, 1, 1}, 1.0f);


    auto res = image.im2colConv(w, 0, 1);
    printf("%zu, %zu, %zu\n", res.shape[0], res.shape[1], res.shape[2]);
    res.dump_value();
}