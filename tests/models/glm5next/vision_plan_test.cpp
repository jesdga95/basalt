// tests/models/glm5next/vision_plan_test.cpp - unit tests for plan_image's min_pixels/max_tokens budget math.
//
// The unit chain, adjudicated against upstream (Copilot review dbId 4952790429 on canary PR #2, false positive):
// Hparams::min_pixels (include/basalt/vision/mmproj.hpp) is a raw input pixel area - the same convention as
// deepseek41's plan and hy4flash's processor note, and what tools/convert/deepseek41_release.py writes from the
// source vision_config.  plan_image converts it to merged tokens by dividing by (patch * merge)^2 = 784 raw pixels
// per token, then back to the spatiotemporal budget by multiplying by pixels_per_token = temporal_factor(2) * 784
// = 1568 - matching Glm5NextImageProcessorPil.smart_resize in huggingface/transformers (models/glm5_next), whose
// min_image_tokens/max_image_tokens are token counts (processor_config.json: 16 and 8000) that smart_resize
// multiplies by the same pixels_per_token.  The temporal factor therefore appears on both sides of every budget
// comparison and cancels: a declared minimum M keeps the aligned raw area at >= ceil(M/784) * 784, i.e. the
// metadata value used directly as the pixel-area floor.  No shipped pack states clip.vision.image_min_pixels
// (all three GLM-5.3-Flash mmproj GGUFs carry 26 KV keys without it), so the 16-token default - upstream's own
// min_image_tokens - is the path every real picture takes.
#include "models/glm5next/vision.hpp"

#include <cstdio>

using namespace basalt::models::glm5next;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

}  // namespace

int main() {
    // The default path (min_pixels absent): the 16 merged-token floor of upstream's min_image_tokens.
    // A 56x56 picture has budget 2*56*56 = 6272 < 16*1568 = 25088, so it upscales by sqrt(25088/6272) = 2
    // to a 112x112 canvas - exactly 16 merged tokens at (14*2)^2 = 784 raw pixels each.
    {
        const VisionPlan pl = plan_image(56, 56, 2, 0);
        check(pl.width == 112 && pl.height == 112, "default floor upscales 56x56 to 112x112");
        check(pl.n_tokens() == 16, "default floor is 16 merged tokens");
    }
    // A canvas already at the floor is left alone: 112x112 has budget exactly 25088.
    {
        const VisionPlan pl = plan_image(112, 112, 2, 0);
        check(pl.width == 112 && pl.height == 112 && pl.n_tokens() == 16, "at-floor canvas stays 112x112");
    }
    // A declared minimum is a raw pixel area: 25088 px is 32 merged tokens (25088/784), budget 32*1568 = 50176.
    // The 56x56 picture upscales by sqrt(50176/6272) = sqrt(8): ceil(56*2.828) = 159 aligns to 168, so the
    // canvas is 168x168 - raw area 28224 >= 25088 and 36 tokens >= 32.  The declared area is honoured as the
    // floor; it is neither halved (a 25088 budget would floor at 12544 raw px) nor doubled.
    {
        const VisionPlan pl = plan_image(56, 56, 2, 25088);
        check(pl.width == 168 && pl.height == 168, "min_pixels=25088 upscales 56x56 to 168x168");
        check((int64_t) pl.width * pl.height >= 25088, "canvas raw area covers the declared minimum");
        check(pl.n_tokens() >= 32, "token count covers ceil(25088/784) = 32 merged tokens");
    }
    // The raw-area and token readings meet at a clean point: a declared 16*784 = 12544 px is the same floor as
    // the default 16 tokens, so both plans land on the same canvas.
    {
        const VisionPlan declared = plan_image(56, 56, 2, 16 * 784);
        const VisionPlan def = plan_image(56, 56, 2, 0);
        check(declared.width == def.width && declared.height == def.height &&
                  declared.n_tokens() == def.n_tokens(),
              "a 16-token raw-area minimum equals the default floor");
    }
    // The ceiling: 4000x3000 is cut to kVisionMaxTokens = 8000 merged tokens (budget 8000*1568).
    {
        const VisionPlan pl = plan_image(4000, 3000, 2, 0);
        check(pl.n_tokens() <= kVisionMaxTokens, "4000x3000 within max_tokens");
        check((int64_t) 2 * pl.width * pl.height <= (int64_t) kVisionMaxTokens * 1568,
              "4000x3000 budget within max_pixels");
    }
    // No spurious upscale above the floor: 224x224 stays 224x224 at 64 merged tokens.
    {
        const VisionPlan pl = plan_image(224, 224, 2, 0);
        check(pl.width == 224 && pl.height == 224 && pl.n_tokens() == 64, "224x224 stays 224x224");
    }

    std::printf(g_fail ? "FAILED\n" : "all ok\n");
    return g_fail ? 1 : 0;
}
