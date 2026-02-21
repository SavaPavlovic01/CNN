#include <iostream>
#include "OpenClContext.hpp"
#include <vector>
#include "Tensor.hpp"
#include "Linear.hpp"
#include "ReLu.hpp"
#include "Mse.hpp"
#include "Conv2d.hpp"

#define XOR_EPOCHS 2000

void xor_example() {
    // XOR inputs (4x2)
    Tensor X({4, 2}, {
        0, 0,
        0, 1,
        1, 0,
        1, 1
    });

    // Targets (4x1)
    Tensor Y({4, 1}, {
        0,
        1,
        1,
        0
    });

    Linear l1(2, 4);
    ReLu relu;
    Linear l2(4, 1);
    MSE mse;

    for (int epoch = 0; epoch <= XOR_EPOCHS; epoch++) {
        // Forward
        auto h1 = l1.forward(X);
        auto a1 = relu.forward(h1);
        auto out = l2.forward(a1);

        float loss = mse.forward(out, Y);

        // Backward
        auto dloss = mse.backward();
        auto d2 = l2.backward(dloss);
        auto d1_relu = relu.backward(d2);
        l1.backward(d1_relu);


        // Update
        float lr = 0.1;
        l2.weight.sgd_update(lr);
        l2.bias.sgd_update(lr);
        l1.weight.sgd_update(lr);
        l1.bias.sgd_update(lr);

        if (epoch % 500 == 0) {
            std::cout << "Epoch " << epoch
                    << " Loss: " << loss << std::endl;
        }
    }


}

int main() {
    std::vector<float> X_data;
    for(int i{0}; i < 16; i++) X_data.push_back(i + 1);
    Tensor X({2, 2, 2, 2}, X_data);
    Tensor Y({1, 2, 1, 1}, {1, 2});
    Tensor zeros = Tensor::zeros({1});

    Conv2d convLayer(Y, 1);

    Tensor test = convLayer.forward(X); 
    Tensor ones = Tensor::fill({2, 1, 2, 2}, 1.0f);
    auto grad = convLayer.backward(ones);
    convLayer.dump_grads();
    grad.dump_value();
    printf("===================================\n");

    std::vector<float> test_data = test.get_data();
    for(int i{0}; i < test.numel; i++) {
        printf("%f\n", test_data[i]);
    }
}