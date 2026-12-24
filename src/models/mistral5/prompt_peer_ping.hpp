// src/models/mistral5/prompt_peer_ping.hpp - CUDA-free helpers for prompt direct-peer clock keepalive words.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

struct PeerPingTarget {
    int device = -1;
    bool direct = false;
    void* stream = nullptr;
};

struct PeerPingStatus {
    bool ok = true;
    int code = 0;
    std::string err;
};

// Allocates one optional keepalive word per direct peer that has a stream.
// An out-of-memory result clears only that error and leaves that peer's word null.
// Any other error or failed device restore frees earlier words without clearing the
// last error, attempts to restore the original device, and reports failure.
template <class Ops>
inline PeerPingStatus alloc_peer_ping_words(const std::vector<PeerPingTarget>& peers, std::vector<void*>& words,
                                            Ops&& ops) {
    words.clear();
    if (peers.empty()) return {};
    const auto cleanup = [&](int restore_dev, bool restore) {
        int cleanup_code = 0;
        std::string cleanup_err;
        for (size_t c = 0; c < words.size(); ++c) {
            if (!words[c]) continue;
            const int s_code = ops.set_device(peers[c].device);
            if (s_code != ops.ok_code) {
                if (cleanup_code == 0) {
                    cleanup_code = s_code;
                    cleanup_err = "cannot select peer device " + std::to_string(peers[c].device) +
                                  " to free prompt keepalive word (status " + std::to_string(s_code) + ")";
                }
                continue;
            }
            const int f_code = ops.free_word(words[c]);
            words[c] = nullptr;
            if (f_code != ops.ok_code && cleanup_code == 0) {
                cleanup_code = f_code;
                cleanup_err = "cannot free prompt keepalive word on device " + std::to_string(peers[c].device) +
                              " (status " + std::to_string(f_code) + ")";
            }
        }
        words.clear();
        if (restore) {
            const int r_code = ops.set_device(restore_dev);
            if (r_code != ops.ok_code && cleanup_code == 0) {
                cleanup_code = r_code;
                cleanup_err = "cannot restore device " + std::to_string(restore_dev) +
                              " after prompt keepalive setup (status " + std::to_string(r_code) + ")";
            }
        }
        return PeerPingStatus{cleanup_code == 0, cleanup_code, cleanup_err};
    };

    int saved = -1;
    bool have_saved = false;
    for (size_t c = 0; c < peers.size(); ++c) {
        if (!peers[c].direct || !peers[c].stream) continue;
        if (!have_saved) {
            const int g_code = ops.get_device(&saved);
            if (g_code != ops.ok_code) {
                return {false, g_code,
                        "cannot query current device for prompt keepalive setup (status " + std::to_string(g_code) +
                            ")"};
            }
            have_saved = true;
        }
        const int s_code = ops.set_device(peers[c].device);
        if (s_code != ops.ok_code) {
            const PeerPingStatus c_st = cleanup(saved, have_saved);
            return {false, s_code,
                    "cannot select peer device " + std::to_string(peers[c].device) +
                        " for prompt keepalive setup (status " + std::to_string(s_code) + ")" +
                        (c_st.code != 0 ? "; " + c_st.err : "")};
        }
        void* p = nullptr;
        const int m_code = ops.malloc_word(&p);
        if (m_code == ops.ok_code && p) {
            if (words.empty()) words.assign(peers.size(), nullptr);
            words[c] = p;
            continue;
        }
        if (m_code == ops.oom_code || (m_code == ops.ok_code && !p)) {
            if (m_code == ops.oom_code) ops.clear_last_error();
            continue;
        }
        const PeerPingStatus c_st = cleanup(saved, have_saved);
        return {false, m_code,
                "cannot allocate prompt keepalive word on device " + std::to_string(peers[c].device) +
                    " (status " + std::to_string(m_code) + ")" + (c_st.code != 0 ? "; " + c_st.err : "")};
    }
    if (have_saved) {
        const int r_code = ops.set_device(saved);
        if (r_code != ops.ok_code) {
            const PeerPingStatus c_st = cleanup(saved, !words.empty());
            return {false, r_code,
                    "cannot restore device " + std::to_string(saved) +
                        " after prompt keepalive setup (status " + std::to_string(r_code) + ")" +
                        (c_st.code != 0 ? "; " + c_st.err : "")};
        }
    }
    return {};
}

// Writes one byte to each direct peer's keepalive word on its own stream.
// Never clears the last error; stops issuing further pings on the first failure,
// attempts to restore the original device, and propagates any failure (including
// a failed restore) to the caller.
template <class Ops>
inline PeerPingStatus ping_peer_words(const std::vector<PeerPingTarget>& peers, const std::vector<void*>& words,
                                      Ops&& ops) {
    if (peers.empty() || words.empty()) return {};
    int saved = -1;
    bool have_saved = false;
    int first_code = 0;
    std::string first_err;
    const size_t n = peers.size() < words.size() ? peers.size() : words.size();
    for (size_t c = 0; c < n; ++c) {
        if (!peers[c].direct || !peers[c].stream || !words[c]) continue;
        if (!have_saved) {
            const int g_code = ops.get_device(&saved);
            if (g_code != ops.ok_code) {
                return {false, g_code,
                        "cannot query current device for prompt keepalive ping (status " + std::to_string(g_code) +
                            ")"};
            }
            have_saved = true;
        }
        const int s_code = ops.set_device(peers[c].device);
        if (s_code != ops.ok_code) {
            first_code = s_code;
            first_err = "cannot select peer device " + std::to_string(peers[c].device) +
                        " for prompt keepalive ping (status " + std::to_string(s_code) + ")";
            break;
        }
        const int k_code = ops.memset_word(words[c], peers[c].stream);
        if (k_code != ops.ok_code) {
            first_code = k_code;
            first_err = "prompt keepalive memset failed on device " + std::to_string(peers[c].device) +
                        " (status " + std::to_string(k_code) + ")";
            break;
        }
    }
    if (have_saved) {
        const int r_code = ops.set_device(saved);
        if (r_code != ops.ok_code) {
            const std::string r_err = "cannot restore device " + std::to_string(saved) +
                                      " after prompt keepalive ping (status " + std::to_string(r_code) + ")";
            if (first_code == 0) {
                first_code = r_code;
                first_err = r_err;
            } else {
                first_err += "; " + r_err;
            }
        }
    }
    if (first_code != 0) return {false, first_code, first_err};
    return {};
}

}  // namespace basalt::models::mistral5
