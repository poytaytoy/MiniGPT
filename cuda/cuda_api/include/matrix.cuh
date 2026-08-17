#include "global_def.cuh"

class GemmError { 
public:
    enum ErrorCode {
        InvalidDimensions = 1,
        CublasCreateFailed = 2,
        CublasGemmFailed = 3
    };

    GemmError(ErrorCode code) : code_(code) {}

    ErrorCode code() const { return code_; }
private:
    ErrorCode code_;
};

void gemm(
    const Matrix_device_ptr& A,
    bool transpose_A,
    const Matrix_device_ptr& B,
    bool transpose_B,
    half scalar_AB,
    Matrix_device_ptr& C,
    half scalar_C
);

extern "C" {
    
int gemm_c(
    Matrix_device_ptr A,
    int transpose_A,
    Matrix_device_ptr B,
    int transpose_B,
    half scalar_AB,
    Matrix_device_ptr C,
    half scalar_C
) {
    try {
        gemm(
            A,
            transpose_A != 0,
            B,
            transpose_B != 0,
            scalar_AB,
            C,
            scalar_C
        );

        return 0;
    }
    catch (const GemmError& e) {
        return static_cast<int>(e.code());
    }
    catch (...) {
        return -1;
    }
}

}