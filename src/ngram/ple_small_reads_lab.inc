// src/ngram/ple_small_reads_lab.inc - lab: part of ple_reader.cpp's PleReader::Impl (included inside the struct): what the large reads
// nobody waits for (LAB_LEARN_BESIDE) learn of the rows' reads.
    // lab: nothing is out (under `mu`): the large reads nobody waits for may go on
    void lab_idle() { if (!busy() && queue.empty()) platform::lab_small_reads().store(0, std::memory_order_relaxed); }

    // lab: one step of the open reader for a thread that the rows' reads hold back, as `ready` does it: only when no other thread owns the
    // file, and without waiting for the drive. With the file in other hands its owner takes the reads in and calls lab_idle.
    static void lab_take() {
        const std::lock_guard<std::mutex> open(g_diag_mu);   // the reader stays open meanwhile
        if (g_diag_reader == nullptr) return;
        Impl& m = *g_diag_reader->impl_;
        std::unique_lock<std::mutex> lk(m.mu, std::try_to_lock);
        if (!lk.owns_lock() || m.io_owner) return;
        m.io_owner = true;
        (void) m.reap_step(lk, /*block=*/false);
        m.io_owner = false;
        m.signal_done();
        if (!m.queue.empty()) m.cv_work.notify_one();
    }
