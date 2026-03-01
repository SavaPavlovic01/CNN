#pragma once
#include  "OpenClContext.hpp"
#include <random>



class Tensor {
public:
    std::vector<size_t> shape;
    size_t numel;

    cl_mem data;
    cl_mem grad;
    cl_mem aux_data = nullptr;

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

        this->data = context.allocateBuffer(numel * sizeof(float), CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, (void*)data.data());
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
        return Tensor::fill(shape, 0.0f);
    }

    static Tensor fill(const std::vector<size_t> shape, const float fill) {
        size_t numel = 1;
        for(auto& s: shape) numel *= s;

        auto& context = OpenCLContext::get();
        cl_mem buffer = context.allocateBuffer(numel * sizeof(float));
        context.fillBuffer(buffer, numel, fill);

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

    Tensor conv2d(const Tensor& kernel, const Tensor& bias, const size_t kernel_size) const {
        if(shape.size() != 4 || kernel.shape.size() != 4) {
            printf("someone has a wrong shape\n");
            throw std::runtime_error("shape error");
        }
        auto& context = OpenCLContext::get();
        
        auto cl_kernel = context.get_kernel_by_name("conv2d_forward_naive").value();

        size_t out_height = shape[2] - kernel_size + 1;
        size_t out_widht = shape[3] - kernel_size + 1;

        size_t out_size = shape[0] * bias.shape[0] * out_height * out_widht;
        cl_mem out_data = context.allocateBuffer(out_size * sizeof(float));
        cl_int temp = context.setArgs(cl_kernel, data, kernel.data, bias.data, out_data, shape[0], shape[1], shape[2], shape[3], kernel.shape[0], kernel_size);

        context.runKernel(cl_kernel, {shape[0], bias.shape[0], out_height * out_widht});

        return Tensor({shape[0], bias.shape[0], out_height, out_widht}, out_data);
    }

    void dump_grad() const {
        auto& context = OpenCLContext::get();
        std::vector<float> buf(numel);
        context.readGpuBuffer(grad, numel * sizeof(float), buf.data());
        printf("dumping grad\n");
        for(auto& val : buf) {
            printf("%f\n", val);
        }
    }

    void dump_value() const {
        auto& context = OpenCLContext::get();
        std::vector<float> buf(numel);
        context.readGpuBuffer(data, numel * sizeof(float), buf.data());
        printf("dumping value\n");
        for(auto& val : buf) {
            printf("%f\n", val);
        }
    }

    // only for shape (N, C, H, W)
    Tensor maxpool(size_t pool_height = 2, size_t pool_width = 2, size_t stride_height = 2, size_t stride_width = 2) const {
        auto& context = OpenCLContext::get();
        auto kernel = context.get_kernel_by_name("maxpool2d_forward_naive").value();

        size_t new_height = (shape[2] - pool_height) / stride_height + 1;
        size_t new_width = (shape[3] - pool_width) / stride_width + 1;

        size_t buf_sizes = shape[0] * shape[1] * new_height * new_width * sizeof(float);
        cl_mem dest = context.allocateBuffer(buf_sizes);
        cl_mem argmax = context.allocateBuffer(buf_sizes);

        context.setArgs(kernel, data, dest, argmax, shape[0], shape[1], shape[2], shape[3], pool_height, pool_width, stride_height, stride_width, new_height, new_width);
        context.runKernel(kernel, {new_width, new_height, shape[0] * shape[1]});
        Tensor ret = Tensor({shape[0], shape[1], new_height, new_width}, dest);
        ret.aux_data = argmax;
        return ret;
    }

    // this should have shape N * C * H * W
    // weights should have OC * C * KS * KS
    Tensor im2colConv(const Tensor& weights, size_t padding = 1, size_t stride = 1) const {
        auto& context = OpenCLContext::get(); 
        auto kernel = context.get_kernel_by_name("conv2d_fused").value();
        size_t output_h = (shape[2] + 2 * padding - weights.shape[2]) / stride + 1;
        size_t output_w = (shape[3] + 2* padding - weights.shape[2]) / stride + 1;

        cl_mem output = context.allocateBuffer(sizeof(float) * weights.shape[0] * output_h * output_w);

        context.setArgs(kernel, data, weights.data, output, shape[0], shape[1], shape[2], shape[3], weights.shape[0], weights.shape[2], weights.shape[3], output_h, output_w, stride, padding);
        context.runKernel(kernel, {output_h, output_w, shape[0] * weights.shape[0]});
        return Tensor({shape[0], weights.shape[0], output_h, shape[0] * output_w}, output);
    }

};