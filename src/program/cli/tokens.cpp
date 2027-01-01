#include "tokens.hpp"

#include "basalt/log.hpp"

#include <charconv>
#include <fstream>
#include <iterator>
#include <locale>
#include <sstream>

namespace basalt::program::cli {

bool parse_i64_list(const char* s, std::vector<int64_t>& out, std::string& err) {
    out.clear();
    const auto invalid = [&] {
        err = "invalid token id: expected an integer in [0, 2147483647]";
        out.clear();
        return false;
    };
    // A request can contain a million IDs. Scan the input directly unless a
    // non-classic locale supplies its own whitespace rules.
    if (std::locale() == std::locale::classic()) {
        const auto delimiter = [](char c) {
            return c == ',' || c == ' ' || (c >= '\t' && c <= '\r');
        };
        const char* const end = s + std::char_traits<char>::length(s);
        while (s != end) {
            if (delimiter(*s)) { ++s; continue; }
            int32_t id = 0;
            const auto parsed = std::from_chars(s, end, id);
            if (parsed.ec != std::errc{} || id < 0 || (parsed.ptr != end && !delimiter(*parsed.ptr))) return invalid();
            out.push_back(id);
            s = parsed.ptr;
        }
    } else {
        std::string text(s);
        for (char& c : text) if (c == ',') c = ' ';
        std::istringstream input(text);
        std::string token;
        while (input >> token) {
            int32_t id = 0;
            const auto parsed = std::from_chars(token.data(), token.data() + token.size(), id);
            if (parsed.ec != std::errc{} || parsed.ptr != token.data() + token.size() || id < 0) return invalid();
            out.push_back(id);
        }
    }
    if (out.empty()) { err = "token list was empty"; return false; }
    return true;
}


std::optional<int> load_tokens_file(const char* path, std::vector<int64_t>& tokens) {
    std::ifstream input(path);
    if (!input) { basalt::log::error("basalt", "cannot open token file"); return 2; }
    std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    if (input.bad()) { basalt::log::error("basalt", "cannot read token file"); return 2; }
    std::string error;
    if (text.find('\0') != std::string::npos) {
        tokens.clear();
        basalt::log::error("basalt", "malformed token file: contains a NUL byte");
        return 2;
    }
    if (!parse_i64_list(text.c_str(), tokens, error)) {
        basalt::log::error("basalt", "malformed token file: %s", error.c_str()); return 2;
    }
    return std::nullopt;
}

std::optional<int> load_spec_oracle(const std::string& path, std::vector<int64_t>& oracle) {
    if (!path.empty()) {
        std::ifstream in(path);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::string e;
        if (!in || text.find('\0') != std::string::npos || !parse_i64_list(text.c_str(), oracle, e)) {
            oracle.clear();
            basalt::log::error("basalt generate", "cannot read --spec-oracle %s", path.c_str());
            return 2;
        }
    }
    return std::nullopt;
}

}  // namespace basalt::program::cli
