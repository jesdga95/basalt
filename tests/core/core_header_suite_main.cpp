#include "../common/suite_main.hpp"

int run_conversation_cache_test();
int run_cell_copy_layout_test();
int run_resident_pack_room_test();

int main(int argc, char** argv) {
    return basalt::test::run_suite("core_header", {
        {"conversation_cache", run_conversation_cache_test},
        {"cell_copy_layout", run_cell_copy_layout_test},
        {"resident_pack_room", run_resident_pack_room_test},
    }, argc, argv);
}
