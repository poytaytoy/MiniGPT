#include "Lambda.cuh"
#include "Reduction.cuh"
#include <limits>

ExternalDevicePtr<half> LayerNorm(BorrowedDevicePtr<half> A) {
    const float column_count = A.columns;

    Reduction::Sum sum;
    Reduction::AtomicSum atomic_sum;

    LocalHostPtr<float> total{Reduction::apply_reduction(A, 0.0f, sum, atomic_sum)};

    auto variance_generator = [&total, column_count](int row) {
        const float row_mean = total.data[row] / column_count;
        return Lambda::SquareDistance{row_mean};
    };

    LocalHostPtr<float> variance;
    {
        LocalDevicePtr<half> copy{A};
        Lambda::apply_lambda_with_lambda_generator(copy, variance_generator);

        variance = LocalHostPtr<float>{Reduction::apply_reduction(copy, 0.0f, sum, atomic_sum)};
    }

    auto normalization_generator = [&total, &variance, column_count](int row) {
        const float local_variance = variance.data[row] / column_count;
        const float local_mean = total.data[row] / column_count;

        return Lambda::Normalize{local_variance, local_mean};
    };

    Lambda::apply_lambda_with_lambda_generator(A, normalization_generator);

    return A;
}

ExternalDevicePtr<half> SoftMax(BorrowedDevicePtr<half> A) {
    Reduction::Maximum max;
    Reduction::AtomicMaximum atomic_max;

    LocalHostPtr<float> max_output{
        Reduction::apply_reduction(A, -std::numeric_limits<float>::infinity(), max, atomic_max)
    };

    auto exponentiate = [&max_output](int row) {
        const float max = max_output.data[row];
        return Lambda::Exponentiate{max};
    };

    Lambda::apply_lambda_with_lambda_generator(A, exponentiate);

    Reduction::Sum sum;
    Reduction::AtomicSum atomic_sum;

    LocalHostPtr<float> total{Reduction::apply_reduction(A, 0.0f, sum, atomic_sum)};

    auto average = [&total](int row) {
        const float local_total = total.data[row];
        return Lambda::Divide{local_total};
    };

    Lambda::apply_lambda_with_lambda_generator(A, average);

    return A;
}

ExternalDevicePtr<half> GeLU(BorrowedDevicePtr<half> A) {
    Lambda::apply_lambda(A, Lambda::Gelu{});

    return A;
}
