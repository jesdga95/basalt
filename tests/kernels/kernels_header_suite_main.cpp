#include "../common/suite_main.hpp"

int run_bf16_bits_test();
int run_route_lossy_test();

int main(int argc, char** argv) {
    return basalt::test::run_suite("kernels_header", {
        {"bf16_bits", run_bf16_bits_test},
        {"route_lossy", run_route_lossy_test},
    }, argc, argv);
}
