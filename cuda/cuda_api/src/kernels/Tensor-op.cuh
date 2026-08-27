#pragma once

#include "Tensor.cuh"
#include "Element.cuh"
#include "GEMM.cuh"

namespace Tensor{

template<typename T, int Rank, int OtherRank>
void add(Tensor<T, T_DEVICE, Rank>& A, const Tensor<T, T_DEVICE, OtherRank>& B) {
    Element::apply_element_operate(A, B, Element::Add<T>{});
}

template<typename Input_T, typename Output_T = Input_T>
Tensor<Output_T, T_DEVICE, 2> mult(
    const Tensor<Input_T, T_DEVICE, 2>& A,
    const Tensor<Input_T, T_DEVICE, 2>& B,
    bool transpose_A,
    bool transpose_B
) {
    const int output_rows = transpose_A ? A.dim[1] : A.dim[0];
    const int inner_dimension_A = transpose_A ? A.dim[0] : A.dim[1];
    const int inner_dimension_B = transpose_B ? B.dim[1] : B.dim[0];
    const int output_columns = transpose_B ? B.dim[0] : B.dim[1];

    if (inner_dimension_A != inner_dimension_B) {
        throw std::invalid_argument("Matrix multiplication inner dimensions do not match");
    }

    Tensor<Output_T, T_DEVICE, 2> C{
        Tensor<Output_T, T_DEVICE, 2>::zeros(Dimension{output_rows, output_columns})
    };

    GEMM::GEMM(
        A,
        transpose_A,
        B,
        transpose_B,
        1.0,
        C,
        0
    );

    return C;
}

} // namespace Tensor
