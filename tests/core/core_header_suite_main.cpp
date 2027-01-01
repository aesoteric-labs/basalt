#include "../common/suite_main.hpp"

int run_conversation_cache_test();
int run_host_vmm_limit_test();
int run_pdl_guardrail_test();
int run_ptab_patch_test();
int run_resident_pack_room_test();

int main(int argc, char** argv) {
    return basalt::test::run_suite("core_header", {
        {"conversation_cache", run_conversation_cache_test},
        {"host_vmm_limit", run_host_vmm_limit_test},
        {"pdl_guardrail", run_pdl_guardrail_test},
        {"ptab_patch", run_ptab_patch_test},
        {"resident_pack_room", run_resident_pack_room_test},
    }, argc, argv);
}
