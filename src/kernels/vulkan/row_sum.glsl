shared float partial[gl_WorkGroupSize.x];

// Only lane zero can consume the sum before the next workgroup barrier.
void row_sum(float sum) {
    uint lane = gl_LocalInvocationIndex;
    partial[lane] = sum;
    for (uint step = gl_WorkGroupSize.x / 2; step > 0; step >>= 1) {
        barrier();
        if (lane < step) partial[lane] += partial[lane + step];
    }
}
