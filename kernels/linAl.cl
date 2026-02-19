__kernel void vecAdd(__global int* a, __global int* b, __global int* dest) {
    int idx = get_global_id(0);
    dest[idx] = a[idx] + b[idx];
}


__kernel void mm_naive(__global float* a, __global float* b, __global float* dest, const size_t M, const size_t N, const size_t C) {
    int row = get_global_id(0);
    int col = get_global_id(1);

    if(row >= M || col >= C) return;

    float res = 0.0f;
    for(int i = 0; i < N; i++) {
        res += a[row * N + i] * b[i * C + col];
    }

    dest[row * C + col] = res;
}

__kernel void add_bias(const __global float* a, const __global float* bias, __global float* dest, const size_t M, const size_t N) {
    int row = get_global_id(0);
    int col = get_global_id(1);

    if(row >= M || col >= N) return;

    dest[row * N + col] = a[row * N + col] + bias[col];
}

__kernel void add_bias_inplace(__global float* a, const __global float* bias, const size_t M, const size_t N) {
    int row = get_global_id(0);
    int col = get_global_id(1);

    if(row >= M || col >= N) return;

    a[row * N + col] += bias[col];
}

__kernel void transpose(const __global float* a, __global float* dest, const size_t M, const size_t N) {
    int i = get_global_id(0);
    int j = get_global_id(1);
    
    if(i >= M || j >= N) return;

    dest[j * M + i] = a[i * N + j];
}

__kernel void sum_cols_naive(const __global float* dY, __global float* db, const size_t batch_size, const size_t out_features) {
    int col = get_global_id(0);

    if(col >= out_features) return;

    float sum = 0.0f;

    for(int i = 0; i < batch_size; i++) {
        sum += dY[i * out_features + col];
    }

    db[col] = sum;
}

__kernel void relu(const __global float* a, global float* dest, const size_t numel) {
    int idx = get_global_id(0);

    if(idx >= numel) return;

    dest[idx] = a[idx] > 0 ? a[idx] : 0.0f; 
}

__kernel void relu_backwards(const __global float* x, const __global float* grad_out, __global float* grad_in, const size_t numel) {
    int idx = get_global_id(0);

    if(idx >= numel) return;

    grad_in[idx] = x[idx] > 0.0f ? grad_out[idx] : 0.0f;
}

__kernel void mse_naive(const __global float* pred, const __global float* target, __global float* out, const size_t size) {
    int idx = get_global_id(0);

    if(idx >= size) return;

    float diff = pred[idx] - target[idx];
    out[idx] = diff * diff;
}

__kernel void mse_backward(const __global float* pred, const __global float* target, __global float* grad, const size_t size, const float scale) {
    int idx = get_global_id(0);

    if(idx > size) return;

    grad[idx] = scale * (pred[idx] - target[idx]);
}

__kernel void sgd_update(__global float* x, const __global float* grad, const size_t numel, const float lr) {
    int idx = get_global_id(0);

    if(idx >= numel) return;

    x[idx] -= grad[idx] * lr;
}

__kernel void conv2d_forward_naive(
    __global const float* input_tensor,      // (batch, in_channels, in_height, in_width)
    __global const float* weight_tensor,     // (out_channels, in_channels, kernel_h, kernel_w)
    __global const float* bias_tensor,       // (out_channels)
    __global float* output_tensor,           // (batch, out_channels, out_height, out_width)

    const size_t batch_size,
    const size_t in_channels,
    const size_t in_height,
    const size_t in_width,

    const size_t out_channels,
    const size_t kernel_size)
{
    size_t batch_index   = get_global_id(0);
    size_t out_channel   = get_global_id(1);
    size_t spatial_index = get_global_id(2);

    size_t out_height = in_height - kernel_size + 1;
    size_t out_width  = in_width  - kernel_size + 1;

    if (batch_index >= batch_size ||
        out_channel >= out_channels ||
        spatial_index >= out_height * out_width)
        return;

    size_t out_y = spatial_index / out_width;
    size_t out_x = spatial_index % out_width;

    float accumulator = 0.0f;

    for (size_t in_channel = 0; in_channel < in_channels; in_channel++) {

        for (size_t kernel_y = 0; kernel_y < kernel_size; kernel_y++) {
            for (size_t kernel_x = 0; kernel_x < kernel_size; kernel_x++) {

                size_t input_y = out_y + kernel_y;
                size_t input_x = out_x + kernel_x;


                size_t input_index =
                    batch_index * (in_channels * in_height * in_width)
                  + in_channel  * (in_height * in_width)
                  + input_y     * in_width
                  + input_x;


                size_t weight_index =
                    out_channel * (in_channels * kernel_size * kernel_size)
                  + in_channel  * (kernel_size * kernel_size)
                  + kernel_y    * kernel_size
                  + kernel_x;

                accumulator +=
                    input_tensor[input_index] *
                    weight_tensor[weight_index];
            }
        }
    }


    size_t output_index =
        batch_index * (out_channels * out_height * out_width)
      + out_channel * (out_height * out_width)
      + out_y       * out_width
      + out_x;

    output_tensor[output_index] =
        accumulator + bias_tensor[out_channel];
}
