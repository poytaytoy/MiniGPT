#include "global_def.cuh"
#include <limits>

ExternalDevicePtr<half> LayerNorm(BorrowedDevicePtr<half> A) {
    const float width = A.width;

    REDUCTION_OP::Sum sum;
    REDUCTION_OP::AtomicSum atomic_sum;

    LocalHostPtr<float> total{apply_reduction(A, 0.0f, sum, atomic_sum)};

    auto variance_generator = [&total, width](int index) {
        const float row_mean = total.data[index] / width;
        return LAMBDA_OP::SquareDistance{row_mean};
    };

    LocalHostPtr<float> variance;
    {
        LocalDevicePtr<half> copy{A};
        apply_lambda_with_lambda_generator(copy, variance_generator);

        variance = LocalHostPtr<float>{apply_reduction(copy, 0.0f, sum, atomic_sum)};
    }

    auto normalization_generator = [&total, &variance, width](int index) {
        const float local_variance = variance.data[index] / width;
        const float local_mean = total.data[index] / width;

        return LAMBDA_OP::Normalize{local_variance, local_mean};
    };

    apply_lambda_with_lambda_generator(A, normalization_generator);

    return A;
}

ExternalDevicePtr<half> SoftMax(BorrowedDevicePtr<half> A) {
    REDUCTION_OP::Maximum max;
    REDUCTION_OP::AtomicMaximum atomic_max;

    LocalHostPtr<float> max_output{apply_reduction(A, -std::numeric_limits<float>::infinity(), max, atomic_max)};

    auto exponentiate = [&max_output](int index) {
        const float max = max_output.data[index];
        return LAMBDA_OP::Exponentiate{max};
    };

    apply_lambda_with_lambda_generator(A, exponentiate);

    REDUCTION_OP::Sum sum;
    REDUCTION_OP::AtomicSum atomic_sum;

    LocalHostPtr<float> total{apply_reduction(A, 0.0f, sum, atomic_sum)};

    auto average = [&total](int index) {
        const float local_total = total.data[index];
        return LAMBDA_OP::Divide{local_total};
    };

    apply_lambda_with_lambda_generator(A, average);

    return A;
}

ExternalDevicePtr<half> GeLU(BorrowedDevicePtr<half> A) {
    apply_lambda(A, LAMBDA_OP::Gelu{});

    return A;
}
