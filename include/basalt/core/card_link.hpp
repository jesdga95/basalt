// include/basalt/core/card_link.hpp - what the cards of a run need to move data between them and from the host: peer
// access for every pair, the host link's measured bandwidth and a card's free memory (architecture/multi-gpu.md).
#pragma once

#include <cstdint>
#include <functional>
#include <string>

namespace basalt::core {

/// Opts the ordered pair `from -> to` into CUDA peer access once per process and verifies data integrity over the
/// link (`cudaMemcpyPeer` DMA in both directions plus direct UVA kernel read/write). If the integrity probe fails
/// (e.g. silent PCIe/IOMMU corruption), peer access is immediately disabled for both directions of the pair, both
/// directions are cached as unusable, and a warning is logged. Returns true iff verified peer access `from -> to`
/// is active.
bool enable_peer_access_pair(int from, int to);

/// True iff ordered pair `from -> to` has verified peer access available. Returns false immediately for `from == to`,
/// negative device indices, or when the pair previously failed verification. For an untested
/// pair, enables and verifies it once via `enable_peer_access_pair(from, to)`.
bool can_access_peer(int from, int to);

/// Verify that a kernel on `from` can store into `to`'s memory without reading peer memory. The source is local to
/// `from`; the destination reads its own buffer back to check the bytes. This is for write-only exchanges and does not
/// enable any path that reads peer memory or uses peer DMA. A failed full link probe does not prevent this check, and
/// read-dependent paths stay on host memory.
bool peer_write_verified(int from, int to);

/// Opts every ordered pair of devices [0, n) into verified peer access, once per process; a pair the driver refuses
/// or that fails the integrity probe is left disabled and its copies go through page-locked host memory. Returns the
/// pairs enabled; `tried` gets the pairs the driver reported as peer-capable.
int enable_peer_access(int n, int& tried);

/// The current device's host->device bandwidth in GB/s from page-locked memory: the fastest burst over up to sixteen
/// rounds of four timed bursts (a disturbance only slows a copy); rounds repeat while the round best keeps moving
/// by more than a tenth, and a plateau counts only after a second of rounds, so a link still stepping up from idle
/// reaches its top speed. -1 when the probe cannot
/// run. `samples`, when given, gets every accepted burst's reading, rounds separated by |.
/// `quiet` drains concurrent host reads before the last round so at least one round has the link to itself.
double probe_h2d_gbps(std::string* samples = nullptr, const std::function<void()>& quiet = {});
/// What it page-locks while it runs.
inline constexpr uint64_t kLinkProbeBytes = 256ull << 20;

/// Bytes free on `device` now; 0 when it cannot be read.
uint64_t card_free_bytes(int device);

}  // namespace basalt::core
