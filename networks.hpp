#pragma once
#include "Tensor.hpp"
#include "Layers.hpp"

#define XOR_EPOCHS 2000

static void xor_mlp() {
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



static void double_image() {
    int image_size = 4;
    int batch = 16;
    int epochs = 2000;

    size_t x_size = batch * 1 * image_size * image_size;

    std::vector<float> X_data;

    for(int i{0}; i < x_size; i++) X_data.push_back((float)rand() / RAND_MAX);
    Tensor X({(size_t)batch, 1, 4, 4}, X_data);
    
    std::vector<float> Y_data;
    for(auto& val : X_data) Y_data.push_back(val * 2.0f);

    Tensor Y({(size_t)batch, 1, 4, 4}, Y_data);

    Conv2d convLayer(1, 1, 1);
    MSE mse{};

    for(int i{0}; i < epochs; i++) {
        Tensor out = convLayer.forward(X);
        float loss = mse.forward(out, Y);

        Tensor grad = mse.backward();
        convLayer.backward(grad);

        convLayer.kernels.sgd_update();
        convLayer.bias.sgd_update();

        if(i % 50 == 0) {
            printf("loss epoch %d: %f\n", i, loss);
        }
    }

}