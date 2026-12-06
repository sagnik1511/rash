#include "rash/rash.hpp"

rash::Tensor activationFromAnotherSource();

int main() {
    return static_cast<double>(activationFromAnotherSource().fetchData()) == 0.5 ? 0 : 1;
}
