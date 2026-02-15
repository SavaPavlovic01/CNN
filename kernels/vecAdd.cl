__kernel void vecAdd(__global int* a, __global int* b, __global int* dest) {
    int idx = get_global_id(0);
    dest[idx] = a[idx] + b[idx];
}