// src/models/qwen4exp/serve/qfn_image.cpp - a request's image positions and the quality gate's chunk.
#include "basalt/core/device_copy.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_request.hpp"
#include "basalt/vision/mrope_positions.hpp"

namespace basalt::models::qwen4exp::serve {

bool QfnRequest::parse_begin() { return !runtime_.mtp_on || runtime_.mtp.use_main(runtime_.err); }
float QfnRequest::default_relax() const { return runtime_.o.relaxed_drafting; }

Flow QfnRequest::prepare_image() {
    if (const Flow flow = begin_quality_gate(runtime_.ppl_base, runtime_.ppl_out, runtime_.S); flow != Flow::proceed) return flow;
    if (geni || !runtime_.mrope_identity) {
        if (runtime_.batch_on()) {
            if (runtime_.admit_slot >= 0) {
                basalt::log::info("basalt serve",
                                  "M-RoPE: slot %d waits for active batch slots to finish before switching image table",
                                  runtime_.admit_slot);
                std::printf("BWAIT %d\n", runtime_.admit_slot);
                std::fflush(stdout);
                runtime_.admit_slot = -1;
                runtime_.admit_hold = false;
                return Flow::next;
            }
            std::printf("ERR cannot switch image M-RoPE table while another batch slot is actively decoding\n");
            std::fflush(stdout);
            return Flow::next;
        }
        // positions for every cell this request can reach; the identity again for a text request
        std::string ve;
        runtime_.row_ptr.assign((size_t) n, nullptr);
        const int64_t cells = (int64_t) runtime_.mrope_host.size() / 3;
        auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
            runtime_.mrope_host[(size_t) c * 3] = (int32_t) t;
            runtime_.mrope_host[(size_t) c * 3 + 1] = (int32_t) h;
            runtime_.mrope_host[(size_t) c * 3 + 2] = (int32_t) w;
        };
        if (!geni) {
            for (int64_t c = 0; c < cells; ++c) put(c, c, c, c);
        } else {
            struct Img { int64_t n, nx, ny; size_t off; };
            std::vector<Img> imgs;
            runtime_.img_rows.clear();
            std::FILE* f = std::fopen(emb_path.c_str(), "rb");
            if (!f) ve = "cannot open " + emb_path;
            while (f && ve.empty()) {
                int32_t hdr[5];
                const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
                if (got == 0) break;
                if (got != 5 || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[2] < 1 || hdr[3] < 1 ||
                    (int64_t) hdr[2] * hdr[3] != hdr[1] || hdr[4] != (int32_t) runtime_.g.n_embd) {
                    ve = "bad embeddings file (expected basalt-vision records of width " +
                         std::to_string((long long) runtime_.g.n_embd) + ")";
                    break;
                }
                const size_t off = runtime_.img_rows.size(), cnt = (size_t) hdr[1] * (size_t) hdr[4];
                runtime_.img_rows.resize(off + cnt);
                if (std::fread(runtime_.img_rows.data() + off, sizeof(float), cnt, f) != cnt) { ve = "short embeddings file"; break; }
                imgs.push_back({hdr[1], hdr[2], hdr[3], off});
            }
            if (f) std::fclose(f);
            // the table holds one entry per cell: a longer prompt is refused before any is written
            if (ve.empty() && (n > cells || n > runtime_.o.max_context))
                ve = "prompt (" + std::to_string((long long) n) + " tokens) exceeds the context (" +
                     std::to_string((long long) runtime_.o.max_context) + ")";
            // each run of a picture's pad or a video group's takes the next record, in order
            std::vector<int64_t> pads = {runtime_.o.image_pad_id}, runs;
            if (runtime_.o.video_pad_id >= 0) pads.push_back(runtime_.o.video_pad_id);
            std::vector<basalt::vision::MediaGrid> grids;
            for (const Img& im : imgs) grids.push_back({im.n, im.nx, im.ny});
            if (ve.empty()) ve = basalt::vision::mrope_positions(ids.data(), n, pads, grids, cells, runtime_.mrope_host.data(), runs);
            for (size_t k = 0; ve.empty() && k < runs.size(); ++k) {
                const Img& im = imgs[k];
                const int64_t i = runs[k];
                {   // what the conversation cache compares: a picture is its pad, its grid and its embeddings
                    const int64_t grid[4] = {ids[(size_t) i], im.n, im.nx, im.ny};
                    uint64_t h = fnv1a(grid, sizeof grid);
                    h = fnv1a(runtime_.img_rows.data() + im.off, (size_t) im.n * (size_t) runtime_.g.n_embd * sizeof(float), h);
                    runtime_.req_imgs.push_back({i, h});
                }
                for (int64_t j = 0; j < im.n; ++j)
                    runtime_.row_ptr[(size_t) (i + j)] = runtime_.img_rows.data() + im.off + (size_t) j * (size_t) runtime_.g.n_embd;
            }
        }
        cudaDeviceSynchronize();
        // CUDA0's table and, with a layer split, every later stage's (each device reads its own)
        auto upload_mrope = [&]() -> bool {
            bool ok = basalt::core::device_copy(runtime_.d_mrope, runtime_.mrope_host.data(), runtime_.mrope_host.size() * sizeof(int32_t),
                                 cudaMemcpyHostToDevice) == cudaSuccess;
            for (auto& st : runtime_.stages) {
                const basalt::core::OnDevice on(st->dev);
                cudaDeviceSynchronize();
                ok = ok && basalt::core::device_copy(st->mrope, runtime_.mrope_host.data(), runtime_.mrope_host.size() * sizeof(int32_t),
                                      cudaMemcpyHostToDevice) == cudaSuccess;
            }
            return ok;
        };
        if (ve.empty() && !upload_mrope()) ve = "the image position upload failed";
        if (!ve.empty()) {
            // leave the table as the identity so the next text request is untouched
            for (int64_t c = 0; c < cells; ++c) put(c, c, c, c);
            upload_mrope();
            runtime_.mrope_identity = true;
            std::printf("ERR %s\n", ve.c_str());
            std::fflush(stdout);
            return Flow::next;
        }
        runtime_.mrope_identity = !geni;
    }
    runtime_.sp.embd_rows = geni ? runtime_.row_ptr.data() : nullptr;
    return Flow::proceed;
}

}  // namespace basalt::models::qwen4exp::serve
