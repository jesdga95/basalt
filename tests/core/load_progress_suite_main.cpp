#include "../common/suite_main.hpp"

int run_load_progress_test();
int run_load_progress_two_starts_test();
int run_load_progress_tail_test();

int main(int argc, char** argv) {
    return basalt::test::run_suite("load_progress", {
        {"load_progress", run_load_progress_test},
        {"load_progress_two_starts", run_load_progress_two_starts_test},
        {"load_progress_tail", run_load_progress_tail_test},
    }, argc, argv);
}
