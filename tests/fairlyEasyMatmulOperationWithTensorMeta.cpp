// g++ -std=c++20 tests/fairlyEasyMatmulOperationWithTensorMeta.cpp -o matmul -lopenblas
#include <iostream>

#include "../rash/tensorMeta.hpp"

int main() {
    using rash::TensorMeta;

    const TensorMeta vector({1, 2, 3}, {3});
    const TensorMeta batch(std::vector<double>(36, 1.0), {1, 3, 4, 3, 1});
    const auto out = TensorMeta::matmul(vector, batch);

    if (out.shape() != std::vector<int>{1, 3, 4, 1} || out.rawData != std::vector<double>(12, 6.0)) {
        std::cerr << "Unexpected result for vector-by-batched-matrix multiplication\n";
        return 1;
    }
    std::cout << out << '\n';
}
