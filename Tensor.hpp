#pragma once
#include  "OpenClContext.hpp"
#include <random>

class Tensor {
public:
    std::vector<size_t> shape;
    size_t numel;

    cl_mem data;
    cl_mem grad;

    void calc_numel() {
        numel = 1;
        for(auto& s: shape) {
            numel *= s;
        }
    }

    Tensor() {}

    Tensor(const std::vector<size_t> shape): shape(shape) {
        auto& context = OpenCLContext::get();
        calc_numel();

        data = context.allocateBuffer(numel * sizeof(float));
    }

    Tensor(const std::vector<size_t> shape, const std::vector<float> data) : shape(shape) {
        auto& context = OpenCLContext::get();
        calc_numel();

        this->data = context.allocateBuffer(numel * sizeof(float), CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR, (void*)data.data());
    }

    static Tensor randn(const std::vector<size_t> shape, int seed = 42, float scale = 1.0f) {
        size_t numel = 1;
        for(auto& s: shape) numel *= s;
        std::vector<float> tens_data(numel);
        std::mt19937 gen(seed);
        std::normal_distribution<float> dist(0.0f, 1.0f);

        for (size_t i = 0; i < numel; i++) {
            tens_data.data()[i] = dist(gen) * scale;
        }

        return Tensor(shape, tens_data);
    }

    static Tensor zeros(const std::vector<size_t> shape) {
        size_t numel = 1;
        for(auto& s: shape) numel *= s;

        auto& context = OpenCLContext::get();
        cl_mem buffer = context.allocateBuffer(numel * sizeof(float));
        context.fillBuffer(buffer, numel, 0.0f);

        return Tensor(shape, buffer);
    }

    Tensor(const std::vector<size_t> shape, cl_mem data) : shape(shape), data(data) {
        calc_numel();
    }

    std::vector<float> get_data() {
        std::vector<float> dest(numel);
        auto& context = OpenCLContext::get();
        context.readGpuBuffer(data, numel * sizeof(float), dest.data());
        return dest;
    }

    Tensor mm(const Tensor& t1) const {
        if(shape.size() != 2 || t1.shape.size() != 2)  {
            std::cout<<"Wrong size on one of the tensors" << std::endl;
            throw std::runtime_error("Wrong shape");
        }

        auto& context = OpenCLContext::get();
        auto kernel = context.get_kernel_by_name("mm_naive");

        clSetKernelArg(kernel.value(), 0, sizeof(cl_mem), &this->data);
        clSetKernelArg(kernel.value(), 1, sizeof(cl_mem), &t1.data);

        cl_mem dest = context.allocateBuffer(this->shape[0] * t1.shape[1] * sizeof(float));

        clSetKernelArg(kernel.value(), 2, sizeof(cl_mem), &dest);

        clSetKernelArg(kernel.value(), 3, sizeof(size_t), &this->shape[0]);
        clSetKernelArg(kernel.value(), 4, sizeof(size_t), &t1.shape[0]);
        clSetKernelArg(kernel.value(), 5, sizeof(size_t), &t1.shape[1]);

        context.runKernel(kernel.value(), {this->shape[0], t1.shape[1]});

        return Tensor({this->shape[0], t1.shape[1]}, dest);
    }

    Tensor add_bias(const Tensor& bias) {
        if(shape.size() != 2 || bias.shape.size() != 1 || shape[1] != bias.shape[0]) {
            std::cout<<"Wrong size on one of the tensors" << std::endl;
            throw std::runtime_error("Wrong shape");
        } 

        auto& context = OpenCLContext::get();
        auto kernel = context.get_kernel_by_name("add_bias").value();

        clSetKernelArg(kernel, 0, sizeof(cl_mem), &this->data);
        clSetKernelArg(kernel, 1, sizeof(cl_mem), &bias.data);

        cl_mem dest = context.allocateBuffer(numel * sizeof(float));

        clSetKernelArg(kernel, 2, sizeof(cl_mem), &dest);
        clSetKernelArg(kernel, 3, sizeof(size_t), &shape[0]);
        clSetKernelArg(kernel, 4, sizeof(size_t), &shape[1]);

        context.runKernel(kernel, shape);

        return Tensor(shape, dest);
    }

    void add_bias_into(const Tensor& bias) {
        if(shape.size() != 2 || bias.shape.size() != 1 || shape[1] != bias.shape[0]) {
            std::cout<<"Wrong size on one of the tensors" << std::endl;
            throw std::runtime_error("Wrong shape");
        } 

        auto& context = OpenCLContext::get();
        auto kernel = context.get_kernel_by_name("add_bias_inplace").value();

        clSetKernelArg(kernel, 0, sizeof(cl_mem), &this->data);
        clSetKernelArg(kernel, 1, sizeof(cl_mem), &bias.data);


        clSetKernelArg(kernel, 2, sizeof(size_t), &shape[0]);
        clSetKernelArg(kernel, 3, sizeof(size_t), &shape[1]);

        context.runKernel(kernel, shape);
    }

    Tensor transpose() {
        auto& context = OpenCLContext::get();

        auto kernel = context.get_kernel_by_name("transpose").value();

        cl_mem dest = context.allocateBuffer(numel * sizeof(float));

        clSetKernelArg(kernel, 0, sizeof(cl_mem), &data);
        clSetKernelArg(kernel, 1, sizeof(cl_mem), &dest);
        clSetKernelArg(kernel, 2, sizeof(size_t), &shape[0]);
        clSetKernelArg(kernel, 3, sizeof(size_t), &shape[1]);

        context.runKernel(kernel, shape);

        return Tensor({shape[1], shape[0]}, dest);
    }

    Tensor sum_cols() const {
        auto& context = OpenCLContext::get();
        
        auto kernel = context.get_kernel_by_name("sum_cols_naive");

        cl_mem dest = context.allocateBuffer(shape[1] * sizeof(float));

        clSetKernelArg(kernel.value(), 0, sizeof(cl_mem), &data);
        clSetKernelArg(kernel.value(), 1, sizeof(cl_mem), &dest);
        clSetKernelArg(kernel.value(), 2, sizeof(size_t), &shape[0]);
        clSetKernelArg(kernel.value(), 3, sizeof(size_t), &shape[1]);

        context.runKernel(kernel.value(), {shape[1]});

        return Tensor({shape[1]}, dest);
    }

    void zero_grad() {
        OpenCLContext::get().fillBuffer(grad, numel, 0.0f);
    }

    Tensor relu() const {
        auto& context = OpenCLContext::get();

        auto kernel = context.get_kernel_by_name("relu").value();

        cl_mem dest = context.allocateBuffer(numel * sizeof(float));

        clSetKernelArg(kernel, 0, sizeof(cl_mem),  &data);
        clSetKernelArg(kernel, 1, sizeof(cl_mem),  &dest);
        clSetKernelArg(kernel, 2, sizeof(size_t),  &numel);

        context.runKernel(kernel, {numel});

        return Tensor(shape, dest);
    }

    void sgd_update(float lr = 0.1) {
        auto& context = OpenCLContext::get();

        auto kernel = context.get_kernel_by_name("sgd_update").value();

        clSetKernelArg(kernel, 0, sizeof(cl_mem), &data);
        clSetKernelArg(kernel, 1, sizeof(cl_mem), &grad);
        clSetKernelArg(kernel, 2, sizeof(size_t), &numel);
        clSetKernelArg(kernel, 3, sizeof(float), &lr);

        context.runKernel(kernel, {numel});
    }

};