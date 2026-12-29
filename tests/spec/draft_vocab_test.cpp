// tests/spec/draft_vocab_test.cpp - the draft vocabulary reader: headers, ids, the shipped/given rules and the
// layout over chunks. Writes its fixtures to the working directory.
#include "basalt/spec/draft_vocab.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using basalt::spec::read_draft_vocab;

namespace {

int failures = 0;

std::string fixture(const std::string& name, const std::string& body) {
    const std::string path = "draft_vocab_test_" + name + ".txt";
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f || std::fwrite(body.data(), 1, body.size(), f) != body.size() || std::fclose(f) != 0) {
        std::printf("spec_draft_vocab_test: cannot write the fixture %s\n", path.c_str());
        std::exit(1);
    }
    return path;
}

std::string ids_line(int from, int n) {
    std::string s;
    for (int i = 0; i < n; ++i) s += std::to_string(from + i) + (i + 1 < n ? " " : "\n");
    return s;
}

void expect(const char* what, bool ok) {
    std::printf("  %-64s %s\n", what, ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}

// The reader's verdict on `body` against a vocabulary of `n_vocab` tokens.
struct Run {
    std::string err, note;
    std::vector<int32_t> ids;
};
Run run(const std::string& name, const std::string& body, bool given, int n_vocab = 1000, int chunk = 4, int min_ids = 4) {
    Run r;
    r.err = read_draft_vocab(fixture(name, body), given, n_vocab, chunk, min_ids, r.ids, r.note);
    return r;
}

}  // namespace

int main() {
    std::printf("spec_draft_vocab_test:\n");
    const std::string ten = ids_line(100, 10);

    {   // the shipped header's form: ids dealt over 3 chunks of 4 (the last holds 2)
        const Run r = run("shipped", "# a list (n_vocab=1000): 10 ids\n# more comment\n" + ten, false);
        // ranks dealt 0,1,2 to chunks 0,1,2 in turn; chunk 2 holds 2 columns, so once full the deal skips it
        const std::vector<int32_t> dealt = {100, 103, 106, 108, 101, 104, 107, 109, 102, 105};
        expect("shipped header form; ids dealt over the chunks, short last chunk",
               r.err.empty() && r.note.empty() && r.ids == dealt);
    }
    {
        const Run r = run("full", ids_line(0, 8), true, 8);
        expect("two full chunks take alternate ranks including the last vocabulary id",
               r.err.empty() && r.ids == std::vector<int32_t>({0, 2, 4, 6, 1, 3, 5, 7}));
    }
    expect("no header: accepted", run("noheader", ten, true).err.empty());
    expect("header with junk after the count: refused",
           !run("junk", "# n_vocab=1000bogus\n" + ten, true).err.empty());
    expect("header with a NUL after the count: refused",
           !run("nul", std::string("# n_vocab=1000") + '\0' + "x\n" + ten, true).err.empty());
    expect("two counts on one line: refused", !run("twoline", "# n_vocab=1000 n_vocab=999\n" + ten, true).err.empty());
    expect("two counts on two lines: refused", !run("twolines", "# n_vocab=1000\n# n_vocab=999\n" + ten, true).err.empty());
    expect("the same count twice: accepted", run("same", "# n_vocab=1000 (n_vocab=1000)\n" + ten, true).err.empty());
    {
        const Run r = run("other", "# n_vocab=999\n" + ten, false);
        expect("shipped list for another vocabulary: skipped with a note", r.err.empty() && r.ids.empty() && !r.note.empty());
        expect("given list for another vocabulary: refused", !run("other2", "# n_vocab=999\n" + ten, true).err.empty());
    }
    {   // a shipped list for a larger vocabulary holds ids this pack lacks: skipped before any id is judged
        const Run r = run("larger", "# n_vocab=2000\n" + ids_line(1500, 10), false);
        expect("shipped list for a larger vocabulary: skipped, not refused", r.err.empty() && r.ids.empty());
    }
    expect("an id with junk: refused", !run("idjunk", "100 101x 102 103\n", true).err.empty());
    expect("an id with a NUL: refused", !run("idnul", std::string("100 101") + '\0' + "9 102 103\n", true).err.empty());
    expect("a negative id: refused", !run("neg", "100 -1 102 103\n", true).err.empty());
    expect("a repeated id: refused", !run("rep", "100 101 100 103\n", true).err.empty());
    expect("an id past the vocabulary: refused", !run("range", "100 101 1000 103\n", true).err.empty());
    expect("fewer ids than the minimum: refused", !run("few", "100 101 102\n", true).err.empty());
    {
        std::vector<int32_t> ids;
        std::string note;
        expect("missing shipped list: whole vocabulary",
               read_draft_vocab("draft_vocab_test_absent.txt", false, 1000, 4, 4, ids, note).empty() && ids.empty());
        expect("missing given list: refused", !read_draft_vocab("draft_vocab_test_absent.txt", true, 1000, 4, 4, ids, note).empty());
    }
    std::printf("spec_draft_vocab_test: %d failures\n", failures);
    return failures ? 1 : 0;
}
