// src/ngram/ple_row_file_lab.inc - lab: part of ple_reader_cache.hpp's RowCache (included inside the struct): its rows as a file.
    // lab: LAB_ROW_FILE=path: the rows at hand outlive the engine. The file holds a header, then each row's number and bytes, the oldest of a set first.
    // A file of another table is not used: some of its rows are compared with the table itself.
    struct Head {
        char magic[8] = {'B', 'S', 'R', 'O', 'W', 'S', '0', '1'};
        uint64_t table_rows = 0, count = 0;
        uint32_t width = 0, spare = 0;
    };
    void save(const char* path, uint64_t table_rows) {
        const std::string tmp = std::string(path) + ".new";
        std::FILE* const f = std::fopen(tmp.c_str(), "wb");
        if (f == nullptr) return;
        Head h;
        h.table_rows = table_rows, h.count = used, h.width = (uint32_t) width;
        bool ok = std::fwrite(&h, sizeof h, 1, f) == 1;
        for (size_t set = 0; ok && set < sets; ++set)
            for (size_t w = WAYS; ok && w-- > 0;)
                if (const Entry& e = index[set * WAYS + w]; e.row != EMPTY)
                    ok = std::fwrite(&e.row, 4, 1, f) == 1 && std::fwrite(address(e.slot), width, 1, f) == 1;
        ok = std::fclose(f) == 0 && ok;
        if (!ok || std::rename(tmp.c_str(), path) != 0) std::remove(tmp.c_str());
    }
    void load(const char* path, uint64_t table_rows, const std::string& table, uint64_t table_offset) {
        std::FILE* const f = std::fopen(path, "rb");
        if (f == nullptr) return;
        std::FILE* const t = std::fopen(table.c_str(), "rb");
        Head h, want;
        bool ok = t != nullptr && std::fread(&h, sizeof h, 1, f) == 1 && std::memcmp(h.magic, want.magic, 8) == 0 && h.table_rows == table_rows && h.width == width;
        std::vector<uint8_t> bytes(width), there(width);
        const uint64_t every = std::max<uint64_t>(1, h.count / 24);
        uint64_t n = 0;
        for (; ok && n < h.count; ++n) {
            uint32_t row = 0;
            ok = std::fread(&row, 4, 1, f) == 1 && std::fread(bytes.data(), width, 1, f) == 1 && row < table_rows;
            if (ok && n % every == 0)
                ok = std::fseek(t, (long) (table_offset + (uint64_t) row * width), SEEK_SET) == 0 && std::fread(there.data(), width, 1, t) == 1 &&
                     std::memcmp(there.data(), bytes.data(), width) == 0;
            if (ok) insert(row, bytes.data());
        }
        if (t != nullptr) std::fclose(t);
        std::fclose(f);
        if (!ok) init(sets * WAYS, (uint32_t) width);   // nothing of a file that does not fit
        basalt::log::info("basalt", "lab: %llu n-gram rows at hand from %s%s", (unsigned long long) used, path, ok ? "" : " (it does not fit this table)");
    }
