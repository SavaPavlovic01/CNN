#pragma once
#include "Tensor.hpp"

class Linear {
public:
    size_t in_feature;
    size_t out_features;

    Tensor weight;
    Tensor bias;

    Tensor input_cache;

    Linear(size_t in_feature, size_t out_features): in_feature(in_feature), out_features(out_features) {
        weight = Tensor::randn({in_feature, out_features});
        bias = Tensor::randn({out_features});
    }

    Tensor forward(const Tensor& input) {
        input_cache = input;
        Tensor out = input.mm(weight);
        out.add_bias_into(bias);
        return out;
    }

    Tensor backward(const Tensor& dy) {
        Tensor X_t = input_cache.transpose();
        Tensor weight_grad = X_t.mm(dy);

        // TODO: here and bias.grad also, only works since data leaks
        // you would deleted data in the destructor and then this is use after free
        // you need to move the data from weight_grad, so like after that you need weight_grad.data = null or whatever
        weight.grad = weight_grad.data;

        Tensor W_t = weight.transpose();

        Tensor dX = dy.mm(W_t);

        Tensor bias_grad = dy.sum_cols();

        // TODO: look at the comment before
        bias.grad = bias_grad.data;

        return dX;
    }


};