#include "../common/suite_main.hpp"

int run_conv_cache_test();
int run_prompt_checkpoint_test();
int run_prefix_anchor_test();
int run_prompt_parts_test();
int run_batch_plan_test();

int main(int argc, char** argv) {
    return basalt::test::run_suite("program_header", {
        {"conv_cache", run_conv_cache_test},
        {"prompt_checkpoint", run_prompt_checkpoint_test},
        {"prefix_anchor", run_prefix_anchor_test},
        {"prompt_parts", run_prompt_parts_test},
        {"batch_plan", run_batch_plan_test},
    }, argc, argv);
}
