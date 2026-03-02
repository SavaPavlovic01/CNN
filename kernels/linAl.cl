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

__kernel void conv2d_backward_bias_naive(
    __global const float* dY,    // (batch, out_channels, out_height, out_width)
    __global float* db,          // (out_channels)
    const size_t batch_size,
    const size_t out_channels,
    const size_t out_height,
    const size_t out_width
) {
    int oc = get_global_id(0);  

    if (oc >= out_channels)
        return;

    float sum = 0.0f;

    for (int b = 0; b < batch_size; b++) {
        for (int h = 0; h < out_height; h++) {
            for (int w = 0; w < out_width; w++) {
                int idx = b * (out_channels * out_height * out_width)
                        + oc * (out_height * out_width)
                        + h * out_width
                        + w;

                sum += dY[idx];
            }
        }
    }

    db[oc] = sum;
}

__kernel void conv2d_backward_weight_naive(
    __global const float* input_tensor,   // (batch, in_channels, in_height, in_width)
    __global const float* dY_tensor,      // (batch, out_channels, out_height, out_width)
    __global float* dW_tensor,            // (out_channels, in_channels, kernel_size, kernel_size)

    const size_t batch_size,
    const size_t in_channels,
    const size_t in_height,
    const size_t in_width,

    const size_t out_channels,
    const size_t out_height,
    const size_t out_width,

    const size_t kernel_size)
{
    int out_channel = get_global_id(0);
    int in_channel  = get_global_id(1);
    int kernel_idx  = get_global_id(2);

    if (out_channel >= out_channels ||
        in_channel  >= in_channels)
        return;

    int kernel_y = kernel_idx / kernel_size;
    int kernel_x = kernel_idx % kernel_size;

    if (kernel_y >= kernel_size || kernel_x >= kernel_size)
        return;

    float accumulator = 0.0f;

    for (int b = 0; b < batch_size; b++) {
        for (int out_y = 0; out_y < out_height; out_y++) {
            for (int out_x = 0; out_x < out_width; out_x++) {

                int input_y = out_y + kernel_y;
                int input_x = out_x + kernel_x;

                int input_index =
                    b * (in_channels * in_height * in_width)
                  + in_channel * (in_height * in_width)
                  + input_y * in_width
                  + input_x;

                int dY_index =
                    b * (out_channels * out_height * out_width)
                  + out_channel * (out_height * out_width)
                  + out_y * out_width
                  + out_x;

                accumulator +=
                    input_tensor[input_index] *
                    dY_tensor[dY_index];
            }
        }
    }

    int weight_index =
        out_channel * (in_channels * kernel_size * kernel_size)
      + in_channel * (kernel_size * kernel_size)
      + kernel_y * kernel_size
      + kernel_x;

    dW_tensor[weight_index] = accumulator;
}

__kernel void conv2d_backward_input_naive(
    __global const float* dY_tensor,      // (batch, out_channels, out_height, out_width)
    __global const float* weight_tensor,  // (out_channels, in_channels, kernel_size, kernel_size)
    __global float* dX_tensor,            // (batch, in_channels, in_height, in_width)

    const size_t batch_size,
    const size_t in_channels,
    const size_t in_height,
    const size_t in_width,

    const size_t out_channels,
    const size_t out_height,
    const size_t out_width,

    const size_t kernel_size)
{
    int batch_index = get_global_id(0);
    int in_channel  = get_global_id(1);
    int spatial_index = get_global_id(2);

    if (batch_index >= batch_size ||
        in_channel  >= in_channels)
        return;

    int h = spatial_index / in_width;
    int w = spatial_index % in_width;

    if (h >= in_height || w >= in_width)
        return;

    float accumulator = 0.0f;

    for (int out_channel = 0; out_channel < out_channels; out_channel++) {
        for (int kernel_y = 0; kernel_y < kernel_size; kernel_y++) {
            for (int kernel_x = 0; kernel_x < kernel_size; kernel_x++) {

                int out_y = h - kernel_y;
                int out_x = w - kernel_x;

                if (out_y >= 0 && out_y < out_height &&
                    out_x >= 0 && out_x < out_width) {

                    int dY_index =
                        batch_index * (out_channels * out_height * out_width)
                      + out_channel * (out_height * out_width)
                      + out_y * out_width
                      + out_x;

                    int weight_index =
                        out_channel * (in_channels * kernel_size * kernel_size)
                      + in_channel  * (kernel_size * kernel_size)
                      + kernel_y    * kernel_size
                      + kernel_x;

                    accumulator +=
                        dY_tensor[dY_index] *
                        weight_tensor[weight_index];
                }
            }
        }
    }

    int input_index =
        batch_index * (in_channels * in_height * in_width)
      + in_channel * (in_height * in_width)
      + h * in_width
      + w;

    dX_tensor[input_index] = accumulator;
}

__kernel void maxpool2d_forward_naive(
    __global const float* input,
    __global float* output,
    __global size_t* argmax_index,

    const size_t batch_size,
    const size_t num_channels,

    const size_t input_height,
    const size_t input_width,

    const size_t pool_height,
    const size_t pool_width,

    const size_t stride_height,
    const size_t stride_width,

    const size_t output_height,
    const size_t output_width
)
{
    int out_x = get_global_id(0);
    int out_y = get_global_id(1);
    int bc    = get_global_id(2);

    if (out_x >= output_width ||
        out_y >= output_height ||
        bc >= batch_size * num_channels)
        return;

    int batch   = bc / num_channels;
    int channel = bc % num_channels;

    int input_start_y = out_y * stride_height;
    int input_start_x = out_x * stride_width;

    float max_value = -1e20f;
    size_t max_index = 0;

    for (int ky = 0; ky < pool_height; ky++) {
        for (int kx = 0; kx < pool_width; kx++) {

            int input_y = input_start_y + ky;
            int input_x = input_start_x + kx;

            int input_index =
                batch * (num_channels * input_height * input_width) +
                channel * (input_height * input_width) +
                input_y * input_width +
                input_x;

            float value = input[input_index];

            if (value > max_value) {
                max_value = value;
                max_index = input_index;
            }
        }
    }

    int output_index =
        batch * (num_channels * output_height * output_width) +
        channel * (output_height * output_width) +
        out_y * output_width +
        out_x;

    output[output_index] = max_value;
    argmax_index[output_index] = max_index;
}

__kernel void maxpool2d_backward_naive(
    __global const float* dy,
    __global float* dInput,
    __global const int* argmax,

    const int total_input_elements,
    const int total_output_elements
)
{
    int input_id = get_global_id(0);

    if (input_id >= total_input_elements)
        return;

    float grad_sum = 0.0f;

    for (int o = 0; o < total_output_elements; o++) {
        if (argmax[o] == input_id) {
            grad_sum += dy[o];
        }
    }

    dInput[input_id] = grad_sum;
}

__kernel void im2col_kernel(
    __global const float* input,
    __global float* output,

    const size_t C,
    const size_t H,
    const size_t W,

    const size_t KH,
    const size_t KW,

    const size_t OH,
    const size_t OW,

    const size_t stride,
    const size_t padding
)
{
    int col = get_global_id(0); 
    int row = get_global_id(1); 

    if (col >= OH * OW || row >= C * KH * KW)
        return;

    int c  = row / (KH * KW);
    int rem = row % (KH * KW);
    int kh = rem / KW;
    int kw = rem % KW;

    int oh = col / OW;
    int ow = col % OW;

    int ih = oh * stride + kh - padding;
    int iw = ow * stride + kw - padding;

    float val = 0.0f;

    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
        int input_index = c * H * W + ih * W + iw;
        val = input[input_index];
    }

    int N = OH * OW;
    output[row * N + col] = val;
}


__kernel void conv2d_fused(
    __global float* input,
    __global float* weights,
    __global float* output,

    const size_t N,
    const size_t C,
    const size_t H,
    const size_t W,

    const size_t OC,
    const size_t KH,
    const size_t KW,

    const size_t OH,
    const size_t OW,

    const size_t stride,
    const size_t padding
)
{
    int ow = get_global_id(0);
    int oh = get_global_id(1);

    int nc_oc = get_global_id(2);

    int batch = nc_oc / OC;
    int out_channel = nc_oc % OC;

    if (batch >= N || oh >= OH || ow >= OW)
        return;

    float sum = 0.0f;

    for (int in_channel = 0; in_channel < C; in_channel++)
    {
        for (int kh = 0; kh < KH; kh++)
        {
            for (int kw = 0; kw < KW; kw++)
            {
                int ih = oh * stride + kh - padding;
                int iw = ow * stride + kw - padding;

                if (ih >= 0 && ih < H &&
                    iw >= 0 && iw < W)
                {
                    int input_index =
                        batch * (C * H * W) +
                        in_channel * (H * W) +
                        ih * W +
                        iw;

                    int weight_index =
                        out_channel * (C * KH * KW) +
                        in_channel * (KH * KW) +
                        kh * KW +
                        kw;

                    sum += input[input_index] *
                           weights[weight_index];
                }
            }
        }
    }

    int output_index =
        batch * (OC * OH * OW) +
        out_channel * (OH * OW) +
        oh * OW +
        ow;

    output[output_index] = sum;
}

// launch W, H, N * C
__kernel void conv2d_backward_input_batch(
    __global float* dOutput,
    __global float* weights,
    __global float* dInput,

    const size_t N,
    const size_t C,
    const size_t H,
    const size_t W,

    const size_t OC,
    const size_t KH,
    const size_t KW,

    const size_t OH,
    const size_t OW,

    const size_t stride,
    const size_t padding
)
{
    int iw = get_global_id(0);
    int ih = get_global_id(1);
    int nc = get_global_id(2);

    int batch = nc / C;
    int ic = nc % C;

    if (batch >= N || ih >= H || iw >= W)
        return;

    float sum = 0.0f;

    for (int oc = 0; oc < OC; oc++)
    {
        for (int kh = 0; kh < KH; kh++)
        {
            for (int kw = 0; kw < KW; kw++)
            {
                int oh = (ih + padding - kh);
                int ow = (iw + padding - kw);

                if (oh % stride == 0 && ow % stride == 0)
                {
                    oh /= stride;
                    ow /= stride;

                    if (oh >= 0 && oh < OH &&
                        ow >= 0 && ow < OW)
                    {
                        int dOut_index =
                            batch * (OC * OH * OW) +
                            oc * (OH * OW) +
                            oh * OW +
                            ow;

                        int weight_index =
                            oc * (C * KH * KW) +
                            ic * (KH * KW) +
                            kh * KW +
                            kw;

                        sum += weights[weight_index] *
                               dOutput[dOut_index];
                    }
                }
            }
        }
    }

    int input_grad_index =
        batch * (C * H * W) +
        ic * (H * W) +
        ih * W +
        iw;

    dInput[input_grad_index] = sum;
}

// launch OC, C, KH * KW
__kernel void conv2d_backward_weight_batch(
    __global float* input,
    __global float* dOutput,
    __global float* dWeights,

    const size_t N,
    const size_t C,
    const size_t H,
    const size_t W,

    const size_t OC,
    const size_t KH,
    const size_t KW,

    const size_t OH,
    const size_t OW,

    const size_t stride,
    const size_t padding
)
{
    int oc = get_global_id(0);
    int ic = get_global_id(1);
    int kidx = get_global_id(2);

    if (oc >= OC || ic >= C || kidx >= KH * KW)
        return;

    int kh = kidx / KW;
    int kw = kidx % KW;

    float sum = 0.0f;

    for (int n = 0; n < N; n++)
    {
        for (int oh = 0; oh < OH; oh++)
        {
            for (int ow = 0; ow < OW; ow++)
            {
                int ih = oh * stride + kh - padding;
                int iw = ow * stride + kw - padding;

                if (ih >= 0 && ih < H &&
                    iw >= 0 && iw < W)
                {
                    int input_index =
                        n * (C * H * W) +
                        ic * (H * W) +
                        ih * W +
                        iw;

                    int dOut_index =
                        n * (OC * OH * OW) +
                        oc * (OH * OW) +
                        oh * OW +
                        ow;

                    sum += input[input_index] *
                           dOutput[dOut_index];
                }
            }
        }
    }

    int weight_index =
        oc * (C * KH * KW) +
        ic * (KH * KW) +
        kh * KW +
        kw;

    dWeights[weight_index] = sum;
}