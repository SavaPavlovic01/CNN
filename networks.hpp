#pragma once
#include "Tensor.hpp"
#include "Layers.hpp"
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>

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


void generate_circle_dataset(
    std::vector<float>& inputs,
    std::vector<float>& targets,
    int dataset_size,
    int height = 16,
    int width = 16)
{
    static std::mt19937 rng(std::random_device{}());

    std::uniform_int_distribution<int> center_dist(4, 11);
    std::uniform_int_distribution<int> radius_dist(2, 4);
    std::uniform_real_distribution<float> noise_dist(-0.05f, 0.05f);

    inputs.resize(dataset_size * height * width);
    targets.resize(dataset_size * 2);

    for (int sample = 0; sample < dataset_size; sample++) {

        int cx = center_dist(rng);
        int cy = center_dist(rng);
        int r  = radius_dist(rng);

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {

                float dx = float(x - cx);
                float dy = float(y - cy);

                float value = (dx*dx + dy*dy <= r*r) ? 1.0f : 0.0f;

                value += noise_dist(rng);
                value = std::clamp(value, 0.0f, 1.0f);

                int idx =
                    sample * height * width +
                    y * width +
                    x;

                inputs[idx] = value;
            }
        }

        targets[sample*2 + 0] = float(cx) / float(width - 1);
        targets[sample*2 + 1] = float(cy) / float(height - 1);
    }
}

void print_image(const std::vector<float>& img, int h=16, int w=16, int index = 0){
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            std::cout << (img[y*w + x + h * w * index] > 0.5f ? "#" : ".");
        }
        std::cout << "\n";
    }
}

static void dot_center() {
    size_t sample_size = 10;
    std::vector<float> X_data;
    std::vector<float> Y_data;

    generate_circle_dataset(X_data, Y_data, sample_size);

    Tensor X({sample_size, 1, 16, 16}, X_data);
    Tensor Y({sample_size, 2}, Y_data);

    Conv2d conv1(1, 8, 3);
    ReLu relu1{};
    MaxPool pool1{};

    Conv2d conv2(8, 16, 3);
    ReLu relu2{};
    MaxPool pool2{};

    Flatten flat{};
    Linear linear1(64, 32, 0.1);
    ReLu relu3{};
    Linear linear2(32, 2, 0.1);
    MSE mse{};

    size_t epochs = 400;
    for(size_t i{0}; i < epochs; i++) {
        auto conv1_out = conv1.forward(X);
        auto relu1_out = relu1.forward(conv1_out);
        auto pool1_out = pool1.forward(relu1_out);

        auto conv2_out = conv2.forward(pool1_out);
        auto relu2_out = relu2.forward(conv2_out);
        auto pool2_out = pool2.forward(relu2_out);

        auto flat_out = flat.forward(pool2_out);
        auto linear1_out = linear1.forward(flat_out);
        auto relu3_out = relu3.forward(linear1_out);
        auto linear2_out = linear2.forward(relu3_out);

        float loss = mse.forward(linear2_out, Y);
        printf("epoch %zu: loss %f\n", i, loss);

        auto dy = mse.backward();
        auto dy1 = linear2.backward(dy);
        auto dy2 = relu3.backward(dy1);
        auto dy3 = linear1.backward(dy2);
        auto dy4 = flat.backward(dy3);
        auto dy5 = pool2.backward(dy4);
        auto dy6 = relu2.backward(dy5);
        auto dy7 = conv2.backward(dy6);
        auto dy8 = pool1.backward(dy7);
        auto dy9 = relu1.backward(dy8);
        conv1.backward(dy9);

        linear2.weight.sgd_update();
        linear2.bias.sgd_update();

        linear1.weight.sgd_update();
        linear1.bias.sgd_update();

        conv2.kernels.sgd_update();
        conv2.bias.sgd_update();

        conv1.kernels.sgd_update();
        conv1.bias.sgd_update();
    }
}