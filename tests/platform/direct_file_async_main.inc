// tests/platform/direct_file_async_main.inc - main() extracted from direct_file_async.cpp.

int main(int argc, char** argv) {
    if (argc > 1) {
#if defined(__linux__)
        if (argc == 2 && std::string(argv[1]) == "--check-idle-psi") {
            try {
                test_indefinite_idle_after_reads(true);
                return 0;
            } catch (const std::exception& e) {
                std::cerr << e.what() << '\n';
                return 1;
            }
        }
#else
        (void) argv;
#endif
        std::cerr << "unsupported test option\n";
        return 1;
    }
    const std::string name = temp_path();
    void* memory = DirectFile::alloc_aligned(4096 * 18);
    try {
        check(memory != nullptr, "buffer allocation");
        {
            std::ofstream f(name, std::ios::binary);
            const std::string bytes(4096 * 16 + 17, 'x');
            f.write(bytes.data(), (std::streamsize) bytes.size());
            check(f.is_open() && (bool) f, ("cannot write the test file to " + name).c_str());
        }
        DirectFile f;
        std::string error;
        call_ok(f.open(name, error), error, "open");
#if defined(__linux__)
        const auto t_start = std::chrono::steady_clock::now();
        Completion timed;
        for (int j = 0; j < 20; ++j) check(f.wait(&timed, 1, 1) == 0, "unexpected completion");
        const auto micros = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t_start).count();
        std::printf("20 idle 1ms waits: %lld us\n", (long long)micros);
        check(micros >= 18000, "1 ms positive wait behaves as a poll");
#endif
        check(f.needs_alignment(), "a default open must need alignment");
        check(!f.submit(1, memory, 4096, 0, error), "unaligned request accepted");
        for (unsigned i = 0; i < 17; ++i)
            call_ok(f.submit(i * 4096, static_cast<char*>(memory) + i * 4096, 4096, i, error), error, "submit");
        std::vector<bool> seen(17);
        unsigned count = 0;
        while (count < 17) {
            Completion c[17]; int n = f.wait(c, 17, 5000);
            check(n > 0, "completion timeout");
            for (int i = 0; i < n; ++i) {
                check(c[i].tag < 17 && !seen[c[i].tag], "wrong or repeated completion");
                seen[c[i].tag] = true; ++count;
                check(c[i].ok && c[i].bytes == (c[i].tag == 16 ? 17u : 4096u), "incorrect full/EOF completion");
                check(static_cast<char*>(memory)[c[i].tag * 4096] == 'x', "read data mismatch");
            }
        }
        std::jthread waker([&] { f.wake(); });
        Completion c; check(f.wait(&c, 1, 5000) == 1 && c.tag == DirectFile::WAKE_TAG, "wake lost");
        waker.join();
        call_ok(f.submit(0, memory, 4096, 99, error), error, "submit before close");
        f.close(); // Must drain outstanding buffer writes before returning.
        std::memset(memory, 0, 4096);
        call_ok(f.open(name, error), error, "reopen");
        check(f.wait(&c, 1, 0) == 0, "stale completion on reopen");
        call_ok(f.submit(0, memory, 4096, 100, error), error, "submit after reopen");
        check(f.wait(&c, 1, 5000) == 1 && c.ok && c.tag == 100, "reopened read failed");
        f.close();
        test_bounded_opens();
        test_mapped_elsewhere();
        test_long_reads_beside_a_view();
        test_failed_read_names_error();
        test_close_with_reads_in_flight(ReadScheduling::Automatic, DirectFile::alignment());
        // At the large-read threshold, Automatic would use shards on physical storage.
        test_close_with_reads_in_flight(ReadScheduling::InlineOnPhysical, 256u << 10);
        const unsigned maxes[] = {1u, 2u, 3u, 7u, 17u};   // one slot and a batch across the boundary
        for (unsigned max : maxes) test_wait_bounds_and_wakes(max);
        test_indefinite_idle_after_reads(false);
        test_submit_batch_and_overflow();
        test_large_reads_beside_small_ones(ReadScheduling::Automatic);
        test_large_reads_beside_small_ones(ReadScheduling::InlineOnPhysical);
#if defined(__linux__)
        test_deep_batch_without_descriptors();
        test_sysfs_direct_physical_block();
#endif
#if defined(_WIN32)
        test_buffered_waiters();
        test_unaligned_buffered_reads();
        test_unbuffered_descriptor();
#else
        test_buffered_fallback_on_tmpfs();
#endif
        DirectFile::free_aligned(memory); std::remove(name.c_str());
        std::cout << "direct_file_async: passed queued/batched reads, short EOF, wake, close drain, reopen, beside a view\n";
        return 0;
    } catch (const std::exception& e) {
        DirectFile::free_aligned(memory); std::remove(name.c_str());
        std::cerr << e.what() << '\n'; return 1;
    }
}
