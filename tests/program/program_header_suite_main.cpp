#include "../common/suite_main.hpp"

int run_media_cache_test();
int run_conv_cache_test();
int run_prefix_anchor_test();
int run_park_mount_test();
int run_prompt_parts_test();
int run_batch_plan_test();
int run_batch_lookup_test();
int run_park_route_test();

int main(int argc, char** argv) {
    return basalt::test::run_suite("program_header", {
        {"media_cache", run_media_cache_test},
        {"conv_cache", run_conv_cache_test},
        {"prefix_anchor", run_prefix_anchor_test},
        {"park_mount", run_park_mount_test},
        {"prompt_parts", run_prompt_parts_test},
        {"batch_plan", run_batch_plan_test},
        {"batch_lookup", run_batch_lookup_test},
        {"park_route", run_park_route_test},
    }, argc, argv);
}
