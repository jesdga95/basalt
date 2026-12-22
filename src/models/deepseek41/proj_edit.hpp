// src/models/deepseek41/proj_edit.hpp - the --proj-edit runtime output-projection edit: a clean-room reader for an
// uncompressed .npz (a ZIP of STORED .npy v1.0/v2.0/v3.0 little-endian float32 arrays) holding the edit's Q basis and
// per-layer scales, and the FP32 low-rank subtraction it describes. The model file stays read only: nothing here is
// written back or re-quantized.
#pragma once

#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

/// The most basis vectors an edit may hold.
constexpr int kProjEditMaxRank = 16;

/// One projection edit, as read from its .npz: the Q basis basis-major (basis[k * n_embd + d] = Q(d, k), the k-th of
/// `rank` edit directions over the n_embd residual) and the per-layer attention and shared-expert scales.
struct ProjEdit {
    int n_embd = 0, n_layers = 0, rank = 0;
    std::vector<float> basis;         ///< [rank, n_embd], basis-major
    std::vector<float> attn_scales;   ///< [n_layers]: the layer's attention-output scale
    std::vector<float> shared_scales; ///< [n_layers]: the layer's shared-expert scale

    bool active() const { return rank > 0; }
    float attn_scale(int il) const {
        return il >= 0 && (size_t) il < attn_scales.size() ? attn_scales[(size_t) il] : 0.0f;
    }
    float shared_scale(int il) const {
        return il >= 0 && (size_t) il < shared_scales.size() ? shared_scales[(size_t) il] : 0.0f;
    }
    /// The layers whose attention / shared-expert scale is not 0.
    int active_attn_layers() const;
    int active_shared_layers() const;
};

/// Reads the edit at `path`: an uncompressed .npz whose Q.npy is (n_embd, rank) and scales.npy (n_layers, 2), both
/// little-endian float32 in either fortran_order, and checks it against the model's geometry (n_embd, n_layers,
/// 1 <= rank <= kProjEditMaxRank, exact payload sizes, finite values). False with `err` set on any problem.
bool load_proj_edit(const std::string& path, int n_embd, int n_layers, ProjEdit& out, std::string& err);

/// The edit's math on the host (the unit test's reference, accumulating in double): for every row t of `rows` and
/// every d of `n_embd`, y[t, d] -= scale * sum_k dot_k * Q(k, d) with dot_k = sum_d' y[t, d'] * Q(k, d'); `q_basis`
/// the basis-major [rank, n_embd] basis. A no-op for rows <= 0, rank <= 0 or scale == 0.
void proj_edit_apply_cpu(float* y, const float* q_basis, int rows, int n_embd, int rank, float scale);

/// The same edit on the device, in place over `rows` rows of `n_embd` floats: one kernel launch on `stream`, no host
/// sync, CUDA-graph safe. A no-op for rows <= 0, rank <= 0, n_embd <= 0 or scale == 0.
void proj_edit_apply(float* y, const float* q_basis, int rows, int n_embd, int rank, float scale, void* stream);

}  // namespace basalt::models::deepseek41
