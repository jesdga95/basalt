// Exercise the solo draft window without a CUDA device.
#include "models/museglimmer/verify_window.hpp"

#include <cstdio>

using basalt::kernels::DraftTree;
using basalt::models::museglimmer::VerifyWindow;

namespace {
int fails = 0;
void check(bool ok, const char* msg) {
    if (!ok) {
        std::printf("FAIL %s\n", msg);
        ++fails;
    }
}
DraftTree chain(float p) {
    DraftTree t{};
    t.n_nodes = 16;
    for (int i = 1; i < t.n_nodes; ++i) {
        t.parent[i] = i - 1;
        t.depth[i] = i;
        t.edge_p[i] = p;
    }
    return t;
}
}  // namespace

int main() {
    VerifyWindow w;
    const DraftTree weak = chain(0.4f), certain = chain(1.0f), mid = chain(0.6f);
    check(w.select(500, weak) == 16, "short contexts keep the full tree");
    check(w.select(125000, weak) == 4, "long context with little mass past the first nodes");
    DraftTree fork = weak;
    fork.parent[2] = 0;
    fork.edge_p[2] *= fork.edge_p[1];
    for (int i = 2; i < fork.n_nodes; ++i) --fork.depth[i];
    check(w.select(125000, fork) == 2, "same probability mass, shorter prefix to avoid a fork");
    check(w.select(125000, mid) == 8, "middle prefix");
    check(w.select(125000, certain) == 16, "a long reliable path still earns the whole window");
    DraftTree tail = certain;
    tail.n_nodes = 5;
    check(w.select(131000, tail) == tail.n_nodes, "never grow a capped tree");

    // Identical tree, identical context, only the previous rounds' hits change.
    VerifyWindow cold, hot;
    for (int j = 16; j > 0; --j) {
        const int a = 125000 - j, b = 125000 - j * 4;
        check(cold.select(a, weak) == 4 && hot.select(b, weak) == 4, "same offers");
        cold.verified(a, 4);
        hot.verified(b, 4);
    }
    check(cold.select(125000, mid) < hot.select(125000, mid), "recent hits matter at the same position");
    check(cold.select(125001, mid) == 8, "an unverified proposal carries no feedback");
    cold.verified(125001, 4);
    check(cold.select(125002, mid) == 8, "a pruned tree does not count as a miss");
    hot.verified(125000, 8);
    check(hot.select(120000, mid) == VerifyWindow{}.select(120000, mid), "a rewind clears the estimate");
    hot.verified(120000, 8);
    check(hot.select(210000, mid) == VerifyWindow{}.select(210000, mid), "a jump is not an accepted draft");
    return fails != 0;
}
