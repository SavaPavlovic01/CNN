#include <iostream>
#include "OpenClContext.hpp"
#include <vector>
#include "Tensor.hpp"
#include "networks.hpp"


int main() {
    Tensor input = Tensor::fill({1, 1, 3, 3}, 1.0f);
    Tensor grad_in = Tensor::fill({1, 1, 3, 3}, 1.0f);
    ConvIm2Col conv(1, 1, 3);

    Tensor out = conv.forward(input);

    Tensor grad_out = conv.backward(grad_in); 
    grad_out.dump_value();
    conv.weights.dump_grad();
}