// The --spec a Mistral 5 start takes when the flags give none: the block drafter's whole block where the start runs it.
#include "basalt/model/adapter.hpp"
#include "basalt/program/options.hpp"
#include "models/mistral5/model.hpp"
#include "tiny_pack.hpp"

#include <cstdio>
#include <memory>
#include <string>

namespace basalt::models::mistral5 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}

int main() {
    using basalt::models::mistral5::kRows;
    const std::string with = std::string(BASALT_TEST_TMPDIR) + "/mistral5_adapter_dflash2.basalt";
    const std::string without = std::string(BASALT_TEST_TMPDIR) + "/mistral5_adapter_plain.basalt";
    if (!write_tiny_pack(with, "dflash2") || !write_tiny_pack(without, "experts")) {
        std::fprintf(stderr, "cannot write the test packs\n");
        return 1;
    }
    const auto adapter = basalt::models::mistral5::make_adapter();
    struct Case {
        const char* what;
        std::string model;
        int batch;
        const char* gpu_mode;
        int given;   // --spec, -1: not given
        int want;
    };
    const Case cases[] = {
        {"a pack with the drafter", with, 1, "", -1, kRows},
        {"the solo session of an unserved start", with, 0, "", -1, kRows},
        {"a pack without it", without, 1, "", -1, 4},
        {"a file that does not open", with + ".missing", 1, "", -1, 4},
        {"several slots", with, 2, "", -1, kRows},
        {"several slots beside a peer", with, 64, "peer", -1, kRows},
        {"a peer", with, 1, "peer", -1, kRows},
        {"a tensor pair", with, 1, "tensor", -1, 4},
        {"--spec 6", with, 1, "", 6, 6},
        {"--spec 0", with, 1, "", 0, 0},
    };
    int failures = 0;
    for (const Case& c : cases) {
        basalt::program::CommonOptions o;
        o.model = c.model, o.batch = c.batch, o.gpu_mode = c.gpu_mode;
        if (c.given >= 0) o.spec = c.given, o.spec_given = true;
        const bool refused = adapter->finish_flags(o).has_value();
        if (!refused && o.spec == c.want && adapter->planned_spec(o) == (c.want >= 2 ? c.want : 0)) continue;
        std::fprintf(stderr, "%s: --spec %d%s, wanted %d\n", c.what, o.spec, refused ? " (refused)" : "", c.want);
        ++failures;
    }
    std::remove(with.c_str());
    std::remove(without.c_str());
    return failures ? 1 : 0;
}
