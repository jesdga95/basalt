static void test_schema_regressions() {
    std::string err;

    // R8-10: pattern_to_rule multi-byte UTF-8, escape/quote quantifier binding, lazy quantifiers, bounds validation
    {
        auto u2 = build(std::string(R"({"type":"string","pattern":"^)") + "\xC3\xA9" + R"(+$"})");
        CHECK(u2 && ok(u2, std::string("\"") + "\xC3\xA9" + "\"") &&
              ok(u2, std::string("\"") + "\xC3\xA9\xC3\xA9\xC3\xA9" + "\"") &&
              !ok(u2, "\"\"") && !pre(u2, "\"a"));
        auto u3 = build(std::string(R"({"type":"string","pattern":"^)") + "\xE4\xB8\xAD" + R"({2,3}$"})");
        CHECK(u3 && ok(u3, std::string("\"") + "\xE4\xB8\xAD\xE4\xB8\xAD" + "\"") &&
              ok(u3, std::string("\"") + "\xE4\xB8\xAD\xE4\xB8\xAD\xE4\xB8\xAD" + "\"") &&
              !ok(u3, std::string("\"") + "\xE4\xB8\xAD" + "\"") &&
              !ok(u3, std::string("\"") + "\xE4\xB8\xAD\xE4\xB8\xAD\xE4\xB8\xAD\xE4\xB8\xAD" + "\""));

        auto esc = build(R"({"type":"string","pattern":"^foo\\.+$"})");
        CHECK(esc && ok(esc, "\"foo.\"") && ok(esc, "\"foo...\"") && !ok(esc, "\"foo.foo.\"") && !ok(esc, "\"foo\""));

        auto qt = build(R"({"type":"string","pattern":"^a\"+$"})");
        CHECK(qt && ok(qt, "\"a\\\"\"") && ok(qt, "\"a\\\"\\\"\"") && !ok(qt, "\"a\"\"") && !ok(qt, "\"a\\\"a\""));

        auto lp = build(R"({"type":"string","pattern":"^a+?$"})");
        CHECK(lp && ok(lp, "\"a\"") && ok(lp, "\"aaa\"") && !ok(lp, "\"\""));
        auto lb = build(R"({"type":"string","pattern":"^a{2,4}?$"})");
        CHECK(lb && ok(lb, "\"aa\"") && ok(lb, "\"aaaa\"") && !ok(lb, "\"\"") && !ok(lb, "\"a\"") && !ok(lb, "\"aaaaa\""));
        auto ls = build(R"({"type":"string","pattern":"^a*?$"})");
        CHECK(ls && ok(ls, "\"\"") && ok(ls, "\"aa\""));
        auto lq = build(R"({"type":"string","pattern":"^a??$"})");
        CHECK(lq && ok(lq, "\"\"") && ok(lq, "\"a\"") && !ok(lq, "\"aa\""));

        // Negative/malformed curly bounds degrade safely; inverted bounds and stacked quantifiers fail cleanly
        auto neg = build(R"({"type":"string","pattern":"^a{-1,3}$"})");
        CHECK(neg && ok(neg, "\"any\""));
        auto open_min = build(R"({"type":"string","pattern":"^a{,3}$"})");
        CHECK(open_min && ok(open_min, "\"any\""));
        CHECK(json_schema_to_gbnf(R"({"type":"string","pattern":"^a{5,2}$"})", err).empty() && !err.empty());
        CHECK(json_schema_to_gbnf(R"({"type":"string","pattern":"^a++$"})", err).empty() && !err.empty());
        CHECK(json_schema_to_gbnf(R"({"type":"string","pattern":"^a???$"})", err).empty() && !err.empty());
    }

    // R8-11 & R2C-2: visit_all_of cyclic $ref, prop.required, duplicate keys, single-branch & non-object allOf
    {
        CHECK(json_schema_to_gbnf(R"({"$defs":{"a":{"$ref":"#/$defs/a"}},"allOf":[{"$ref":"#/$defs/a"}]})", err).empty() && !err.empty());
        CHECK(json_schema_to_gbnf(R"({"$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a"}},"allOf":[{"$ref":"#/$defs/a"},{"type":"object","properties":{"x":{"type":"integer"}}}]})", err).empty() && !err.empty());
        CHECK(json_schema_to_gbnf(R"({"$defs":{"a":{"allOf":[{"$ref":"#/$defs/a"}]}},"$ref":"#/$defs/a"})", err).empty() && !err.empty());

        auto req_opt = build(R"({"allOf":[{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"integer"}},"required":["a"]},{"type":"object","properties":{"c":{"type":"boolean"}}}]})");
        CHECK(req_opt && ok(req_opt, R"({"a":"hi"})") && ok(req_opt, R"({"a":"hi","b":1,"c":true})") && !ok(req_opt, "{}"));

        auto dedup = build(R"({"allOf":[{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]},{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}]})");
        CHECK(dedup && ok(dedup, R"({"a":1})") && !ok(dedup, R"({"a":1,"a":2})"));

        // Pydantic single-branch allOf wrapper over non-object and recursive object
        auto wrap_s = build(R"({"allOf":[{"$ref":"#/$defs/s"}],"$defs":{"s":{"type":"string","minLength":2}}})");
        CHECK(wrap_s && ok(wrap_s, "\"ab\"") && !ok(wrap_s, "\"a\"") && !ok(wrap_s, "{}"));

        auto wrap_rec = build(R"({"$defs":{"Node":{"type":"object","properties":{"v":{"type":"integer"},"next":{"allOf":[{"$ref":"#/$defs/Node"}]}},"required":["v"]}},"$ref":"#/$defs/Node"})");
        CHECK(wrap_rec && ok(wrap_rec, R"({"v":1})") && ok(wrap_rec, R"({"v":1,"next":{"v":2}})"));

        // Multi-branch non-object allOf
        auto str_all = build(R"({"allOf":[{"type":"string"},{"minLength":2}]})");
        CHECK(str_all && ok(str_all, "\"ab\"") && !ok(str_all, "\"a\"") && !ok(str_all, "{}"));
        auto int_all = build(R"({"allOf":[{"type":"integer","minimum":5},{"type":"integer","maximum":10}]})");
        CHECK(int_all && ok(int_all, "5") && ok(int_all, "10") && !ok(int_all, "4") && !ok(int_all, "11") && !ok(int_all, "{}"));
        CHECK(json_schema_to_gbnf(R"({"allOf":[{"enum":["a"]},{"enum":["b"]}]})", err).empty() && !err.empty());
        // integer + number (Home Assistant's HassFanSetSpeed.percentage): an integer under the number's bounds
        auto int_num = build(R"({"allOf":[{"type":"integer"},{"type":"number","minimum":0,"maximum":100}]})");
        CHECK(int_num && ok(int_num, "0") && ok(int_num, "100") && !ok(int_num, "101") && !ok(int_num, "-1") && !ok(int_num, "1.5"));
        auto num_frac = build(R"({"allOf":[{"type":"number","minimum":0.5,"exclusiveMaximum":10},{"type":"integer"}]})");
        CHECK(num_frac && !ok(num_frac, "0") && ok(num_frac, "1") && ok(num_frac, "9") && !ok(num_frac, "10"));
        auto num_huge = build(R"({"allOf":[{"type":"integer"},{"type":"number","maximum":1e300}]})");
        CHECK(num_huge && ok(num_huge, "123456789"));
        // bounds at the int64 limits: in-range values keep their exact bound
        auto near_max = build(R"({"allOf":[{"type":"integer"},{"type":"number","minimum":9.21e18}]})");
        CHECK(near_max && ok(near_max, "9210000000000000000") && !ok(near_max, "9209999999999999999"));
        auto exmin_last = build(R"({"type":"integer","exclusiveMinimum":9223372036854775806})");
        CHECK(exmin_last && ok(exmin_last, "9223372036854775807") && !ok(exmin_last, "9223372036854775806"));
        auto exmax_last = build(R"({"type":"integer","exclusiveMaximum":-9223372036854775807})");
        CHECK(exmax_last && ok(exmax_last, "-9223372036854775808") && !ok(exmax_last, "-9223372036854775807"));
        // a bound past the int64 range on its open side is no limit: the same grammar as no bound at all
        // (not an exclusive bound stepped off the int64 endpoint)
        const std::string plain_int = json_schema_to_gbnf(R"({"type":"integer"})", err);
        const std::string plain_all = json_schema_to_gbnf(R"({"allOf":[{"type":"integer"},{"type":"number"}]})", err);
        CHECK(!plain_int.empty() && !plain_all.empty());
        for (const char* open_side : {
                 R"({"type":"integer","exclusiveMinimum":-9223372036854775809})",
                 R"({"type":"integer","exclusiveMaximum":9223372036854775808})",
                 R"({"type":"integer","exclusiveMinimum":-1e300})",
                 R"({"type":"integer","exclusiveMaximum":1e300})"}) {
            CHECK(json_schema_to_gbnf(open_side, err) == plain_int);
        }
        for (const char* open_side : {
                 R"({"allOf":[{"type":"integer"},{"type":"number","exclusiveMinimum":-1e300}]})",
                 R"({"allOf":[{"type":"integer"},{"type":"number","exclusiveMaximum":1e300}]})"}) {
            CHECK(json_schema_to_gbnf(open_side, err) == plain_all);
        }
        // ...and on its closed side admits no int64, so the schema is rejected rather than admitting the endpoint
        for (const char* none : {
                 R"({"type":"integer","exclusiveMinimum":9223372036854775807})",
                 R"({"type":"integer","exclusiveMaximum":-9223372036854775808})",
                 R"({"type":"integer","minimum":9223372036854775808})",
                 R"({"type":"integer","maximum":-9223372036854775809})",
                 R"({"type":"integer","exclusiveMinimum":1e300})",
                 R"({"type":"integer","maximum":-1e300})",
                 R"({"allOf":[{"type":"integer"},{"type":"number","exclusiveMinimum":1e300}]})",
                 R"({"allOf":[{"type":"integer"},{"type":"number","minimum":1e300}]})",
                 R"({"allOf":[{"type":"integer"},{"type":"number","exclusiveMaximum":-1e300}]})",
                 R"({"allOf":[{"type":"number","exclusiveMaximum":-9.223372036854775808e18},{"type":"integer"}]})"}) {
            err.clear();
            CHECK(json_schema_to_gbnf(none, err).empty() && !err.empty());
        }
        // a number schema keeps ignoring its bounds: it has non-int64 values past them
        auto num_past = build(R"({"type":"number","exclusiveMinimum":1e300})");
        CHECK(num_past && ok(num_past, "1e301"));
        auto num_only_huge = build(R"({"type":"number","minimum":-1e300,"maximum":1e300})");
        CHECK(num_only_huge && ok(num_only_huge, "1.5") && ok(num_only_huge, "-1e100"));
        auto int_min_num = build(R"({"allOf":[{"type":"integer","minimum":-9223372036854775808},{"type":"number","maximum":5}]})");
        CHECK(int_min_num && ok(int_min_num, "-9223372036854775808") && ok(int_min_num, "5") && !ok(int_min_num, "6") && !ok(int_min_num, "-9223372036854775809"));
    }

    // R2C-1: number_text overflow, ULLONG_MAX, and malformed JSON numbers
    {
        auto inf_pos = build(R"({"const":1e309})");
        CHECK(inf_pos && ok(inf_pos, "1e309"));
        auto inf_neg = build(R"({"const":-1e309})");
        CHECK(inf_neg && ok(inf_neg, "-1e309"));
        auto umax = build(R"({"const":18446744073709551615})");
        CHECK(umax && ok(umax, "18446744073709551615"));
        for (const char* bad_num : {R"({"const":-})", R"({"const":01})", R"({"const":1.})", R"({"const":1e+})", R"({"const":1--2})"}) {
            CHECK(json_schema_to_gbnf(bad_num, err).empty() && !err.empty());
        }
    }

    // R2C-3: 16+ digit integer bounds, leading zeros, INT64_MIN safety, inverted bounds
    {
        auto big_min = build(R"({"type":"integer","minimum":2000000000000000})");
        CHECK(big_min && ok(big_min, "2000000000000000") && ok(big_min, "10000000000000000") && !ok(big_min, "1999999999999999"));

        auto min100 = build(R"({"type":"integer","minimum":100})");
        CHECK(min100 && ok(min100, "100") && ok(min100, "105") && ok(min100, "1000") && !ok(min100, "10") && !ok(min100, "19") && !ok(min100, "99"));

        auto min105 = build(R"({"type":"integer","minimum":105})");
        CHECK(min105 && ok(min105, "105") && ok(min105, "110") && ok(min105, "1000") && !ok(min105, "15") && !ok(min105, "104"));

        auto min215 = build(R"({"type":"integer","minimum":215})");
        CHECK(min215 && ok(min215, "215") && ok(min215, "2000") && !ok(min215, "214") && !ok(min215, "209"));

        auto min_i64p1 = build(R"({"type":"integer","minimum":-9223372036854775807})");
        CHECK(min_i64p1 && ok(min_i64p1, "-9223372036854775807") && ok(min_i64p1, "0") && !ok(min_i64p1, "-9223372036854775808"));

        auto max_i64min = build(R"({"type":"integer","maximum":-9223372036854775808})");
        CHECK(max_i64min && ok(max_i64min, "-9223372036854775808") && !ok(max_i64min, "-9223372036854775807"));

        CHECK(json_schema_to_gbnf(R"({"type":"integer","minimum":10,"maximum":5})", err).empty() && !err.empty());
        CHECK(json_schema_to_gbnf(R"({"type":"string","minLength":5,"maxLength":2})", err).empty() && !err.empty());
        CHECK(json_schema_to_gbnf(R"({"type":"array","items":{"type":"integer"},"minItems":3,"maxItems":1})", err).empty() && !err.empty());
    }

    // R2C-4: not_strings escaping, proper prefixes, control bytes, empty-only key
    {
        auto pref = build(R"({"type":"object","properties":{"name":{"type":"string"}},"additionalProperties":{"type":"integer"}})");
        CHECK(pref && ok(pref, R"({"n":1})") && ok(pref, R"({"na":2})") && ok(pref, R"({"nam":3})") && ok(pref, R"({"names":4})") &&
              !ok(pref, R"({"name":5})") && ok(pref, R"({"name":"ok","na":1})"));
        // Reject raw control bytes and invalid escapes in additional keys; accept valid JSON escapes
        const std::string raw_nl = "{\"x\ny\":1}";
        const std::string bad_esc = "{\"x\\zy\":1}";
        const std::string good_esc = "{\"x\\ny\":1}";
        CHECK(pref && !ok(pref, raw_nl) && !ok(pref, bad_esc) && ok(pref, good_esc));

        auto meta = build(R"({"type":"object","properties":{"a]b":{"type":"string"},"a-b":{"type":"string"},"^k":{"type":"string"},"a\\b":{"type":"string"},"a\"b":{"type":"string"}},"additionalProperties":{"type":"integer"}})");
        const std::string k_tab = "{\"a\\tb\":1}";
        const std::string k_bs = "{\"a\\\\b\":1}";
        const std::string k_qt = "{\"a\\\"b\":1}";
        CHECK(meta && ok(meta, R"({"a":1})") && ok(meta, R"({"a]":1})") && ok(meta, R"({"a-":1})") && ok(meta, R"({"^":1})") &&
              ok(meta, R"({"a_b":1})") && ok(meta, k_tab) &&
              !ok(meta, R"({"a]b":1})") && !ok(meta, R"({"a-b":1})") && !ok(meta, R"({"^k":1})") &&
              !ok(meta, k_bs) && !ok(meta, k_qt));

        auto empty_only = build(R"({"type":"object","properties":{"obj":{"type":"object","properties":{"":{"type":"integer"}},"additionalProperties":{"type":"string"}}},"required":["obj"]})");
        CHECK(empty_only && ok(empty_only, R"({"obj":{"":1,"k":"v"}})") && !ok(empty_only, R"({"obj":{"":"v"}})"));
    }

    // R2C-5: resolve_ref aliasing, multi-tool $defs isolation, deref stoul overflow, tool_call_gbnf dedup, "*" sentinel
    {
        auto alias = build(R"({"$defs":{"user_id":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]},"user-id":{"type":"object","properties":{"s":{"type":"string"}},"required":["s"]}},"type":"object","properties":{"a":{"$ref":"#/$defs/user_id"},"b":{"$ref":"#/$defs/user-id"}},"required":["a","b"]})");
        CHECK(alias && ok(alias, R"({"a":{"n":1},"b":{"s":"x"}})") && !ok(alias, R"({"a":{"n":1},"b":{"n":2}})"));

        auto non_ascii = build(std::string(R"({"$defs":{")") + "\xE5\x90\x8D" + R"(":{"type":"object","properties":{"s":{"type":"string"}},"required":["s"]},")" +
                               "\xE5\xB9\xB4" + R"(":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}},"type":"object","properties":{"a":{"$ref":"#/$defs/)" +
                               "\xE5\x90\x8D" + R"("},"b":{"$ref":"#/$defs/)" + "\xE5\xB9\xB4" + R"("}},"required":["a","b"]})");
        CHECK(non_ascii && ok(non_ascii, R"({"a":{"s":"x"},"b":{"n":1}})") && !ok(non_ascii, R"({"a":{"s":"x"},"b":{"s":"y"}})"));

        // Two tools with colliding #/$defs/item names must not alias across documents
        ToolForm saved = tool_form();
        ToolForm jf;
        jf.call_open = "<c>";
        jf.fn_mid = ":";
        jf.fn_close = "";
        jf.call_close = "</c>";
        jf.json_args = true;
        set_tool_form(jf);
        std::string tg = tool_call_gbnf(R"([
            {"name":"t1","parameters":{"$defs":{"item":{"type":"object","properties":{"s":{"type":"string"}},"required":["s"]}},"type":"object","properties":{"x":{"$ref":"#/$defs/item"}},"required":["x"]}},
            {"name":"t2","parameters":{"$defs":{"item":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}},"type":"object","properties":{"x":{"$ref":"#/$defs/item"}},"required":["x"]}}
        ])", ToolGrammarOptions{}, err);
        set_tool_form(saved);
        auto tgg = Grammar::parse(tg, err);
        CHECK(tgg && ok(tgg, R"(<c>t1:{"x":{"s":"ok"}}</c>)") && ok(tgg, R"(<c>t2:{"x":{"n":7}}</c>)") &&
              !ok(tgg, R"(<c>t2:{"x":{"s":"bad"}}</c>)"));

        // Overflowing array index in $ref must not throw uncaught std::out_of_range
        err.clear();
        std::string big_ref = tool_call_gbnf(R"([{"name":"f","parameters":{"items":[{"type":"string"}],"type":"object","properties":{"p":{"$ref":"#/items/999999999999999999999999999"}}}}])",
                                             ToolGrammarOptions{}, err);
        CHECK(!big_ref.empty() && err.empty());

        // Tool parameter named "req1" must not collide with fn0-req1 permutation rule
        std::string req_col = tool_call_gbnf(R"([{"name":"f","parameters":{"type":"object","properties":{"req1":{"type":"integer"},"b":{"type":"integer"}},"required":["req1","b"]}}])",
                                             ToolGrammarOptions{}, err);
        auto rg = Grammar::parse(req_col, err);
        CHECK(rg && ok(rg, "<tool_call>\n<function=f>\n<parameter=b>\n2\n</parameter>\n<parameter=req1>\n1\n</parameter>\n</function>\n</tool_call>"));

        // Property literally named "*" must not collide with additionalProperties sentinel
        auto star_only = build(R"({"type":"object","properties":{"*":{"type":"integer"}},"additionalProperties":false})");
        CHECK(star_only && ok(star_only, R"({"*":1})") && !ok(star_only, R"({"*":1,"*":2})"));

        auto star_req_addl = build(R"({"type":"object","properties":{"*":{"type":"integer"}},"required":["*"],"additionalProperties":{"type":"string"}})");
        CHECK(star_req_addl && ok(star_req_addl, R"({"*":1})") && ok(star_req_addl, R"({"*":1,"k":"v"})") &&
              !ok(star_req_addl, R"({"*":"v"})") && !ok(star_req_addl, R"({"*":1,"*":"v"})"));
    }

    // Strict count parsing, simultaneous minimum+exclusiveMinimum / maximum+exclusiveMaximum, exact INT64_MIN/INT64_MAX bounds
    {
        // get_count 32-bit truncation, negative wrap, and ERANGE overflow must fail
        for (const char* bad_cnt : {
                 R"({"type":"string","minLength":4294967296})",
                 R"({"type":"string","minLength":4294967297})",
                 R"({"type":"string","maxLength":2147483648})",
                 R"({"type":"string","minLength":99999999999999999999999})",
                 R"({"type":"array","items":{"type":"integer"},"minItems":4294967296})",
                 R"({"type":"array","items":{"type":"integer"},"maxItems":-1})",
             }) {
            err.clear();
            CHECK(json_schema_to_gbnf(bad_cnt, err).empty() && !err.empty());
        }
        // Simultaneous minimum + exclusiveMinimum / maximum + exclusiveMaximum keep the tighter bound
        auto both_min = build(R"({"type":"integer","minimum":0,"exclusiveMinimum":5})");
        CHECK(both_min && ok(both_min, "6") && ok(both_min, "100") && !ok(both_min, "5") && !ok(both_min, "0"));
        auto both_min2 = build(R"({"type":"integer","minimum":10,"exclusiveMinimum":5})");
        CHECK(both_min2 && ok(both_min2, "10") && !ok(both_min2, "9"));
        auto both_max = build(R"({"type":"integer","maximum":10,"exclusiveMaximum":5})");
        CHECK(both_max && ok(both_max, "4") && ok(both_max, "-5") && !ok(both_max, "5") && !ok(both_max, "10"));
        auto both_max2 = build(R"({"type":"integer","maximum":3,"exclusiveMaximum":5})");
        CHECK(both_max2 && ok(both_max2, "3") && !ok(both_max2, "4"));
        err.clear();
        CHECK(json_schema_to_gbnf(R"({"type":"integer","minimum":0,"exclusiveMinimum":9223372036854775807})", err).empty() && !err.empty());
        // Fractional bounds round inwards
        auto frac = build(R"({"type":"integer","minimum":0.5,"maximum":2.5})");
        CHECK(frac && ok(frac, "1") && ok(frac, "2") && !ok(frac, "0") && !ok(frac, "3"));
        auto frac_ex = build(R"({"type":"integer","exclusiveMinimum":1.5,"exclusiveMaximum":2.5})");
        CHECK(frac_ex && ok(frac_ex, "2") && !ok(frac_ex, "1") && !ok(frac_ex, "3"));
        // Exact INT64_MIN / INT64_MAX stay bounded (not erased as unbounded sentinel)
        auto min_i64 = build(R"({"type":"integer","minimum":-9223372036854775808})");
        CHECK(min_i64 && ok(min_i64, "-9223372036854775808") && ok(min_i64, "0") && !ok(min_i64, "-9223372036854775809"));
        auto max_i64 = build(R"({"type":"integer","maximum":9223372036854775807})");
        CHECK(max_i64 && ok(max_i64, "9223372036854775807") && ok(max_i64, "-1") && !ok(max_i64, "9223372036854775808"));
        auto exact_i64min = build(R"({"type":"integer","minimum":-9223372036854775808,"maximum":-9223372036854775808})");
        CHECK(exact_i64min && ok(exact_i64min, "-9223372036854775808") && !ok(exact_i64min, "-9223372036854775809") && !ok(exact_i64min, "-9223372036854775807"));
        auto up_to_i64max = build(R"({"type":"integer","minimum":5,"maximum":9223372036854775807})");
        CHECK(up_to_i64max && ok(up_to_i64max, "5") && ok(up_to_i64max, "9223372036854775807") && !ok(up_to_i64max, "4") && !ok(up_to_i64max, "9223372036854775808"));
        // Overflowing double bounds on the closed side fail cleanly
        for (const char* bad_bnd : {
                 R"({"type":"integer","minimum":1e309})",
                 R"({"type":"integer","maximum":-1e309})",
             }) {
            err.clear();
            CHECK(json_schema_to_gbnf(bad_bnd, err).empty() && !err.empty());
        }
    }

    // Reject "type": null / "" / non-string array elements; strict array index & RFC 6901 unescaping in $ref
    {
        for (const char* bad_type : {
                 R"({"type":null})",
                 R"({"type":""})",
                 R"({"type":["string",null]})",
                 R"({"type":[["string"]]})",
                 R"({"type":[123]})",
             }) {
            err.clear();
            CHECK(json_schema_to_gbnf(bad_type, err).empty() && !err.empty());
        }
        // RFC 6901 unescaping (~1 -> /, ~0 -> ~, ~01 -> ~1, ~10 -> /0) in resolve_ref()
        auto ptr = build(R"({
            "$defs": {
                "a/b": {"type": "integer"},
                "a~b": {"type": "boolean"},
                "~1": {"type": "string"},
                "/0": {"type": "null"}
            },
            "type": "object",
            "properties": {
                "p1": {"$ref": "#/$defs/a~1b"},
                "p2": {"$ref": "#/$defs/a~0b"},
                "p3": {"$ref": "#/$defs/~01"},
                "p4": {"$ref": "#/$defs/~10"}
            },
            "required": ["p1", "p2", "p3", "p4"],
            "additionalProperties": false
        })");
        CHECK(ptr && ok(ptr, R"({"p1":7,"p2":true,"p3":"ok","p4":null})") &&
              !ok(ptr, R"({"p1":"no","p2":true,"p3":"ok","p4":null})"));
        // Invalid JSON Pointer escape or malformed array index in resolve_ref() must fail
        for (const char* bad_ref : {
                 R"({"$defs":{"a~2b":{"type":"integer"}},"$ref":"#/$defs/a~2b"})",
                 R"({"$defs":{"a~":{"type":"integer"}},"$ref":"#/$defs/a~"})",
                 R"({"prefixItems":[{"type":"integer"}],"$ref":"#/prefixItems/0foo"})",
                 R"({"prefixItems":[{"type":"integer"}],"$ref":"#/prefixItems/+0"})",
                 R"({"prefixItems":[{"type":"integer"}],"$ref":"#/prefixItems/ 0"})",
                 R"({"prefixItems":[{"type":"integer"}],"$ref":"#/prefixItems/01"})",
                 R"({"prefixItems":[{"type":"integer"}],"$ref":"#/prefixItems/-0"})",
             }) {
            err.clear();
            CHECK(json_schema_to_gbnf(bad_ref, err).empty() && !err.empty());
        }
        // RFC 6901 unescaping in schema_tool_params.cpp deref() (tool parameter $ref to key with '/' and '~')
        std::string dg = tool_call_gbnf(R"([{
            "name": "f",
            "parameters": {
                "type": "object",
                "$defs": {"num/int~v": {"type": "integer"}},
                "properties": {"x": {"$ref": "#/$defs/num~1int~0v"}},
                "required": ["x"]
            }
        }])", ToolGrammarOptions{}, err);
        auto dgg = Grammar::parse(dg, err);
        CHECK(dgg && ok(dgg, "<tool_call>\n<function=f>\n<parameter=x>\n42\n</parameter>\n</function>\n</tool_call>") &&
              !pre(dgg, "<tool_call>\n<function=f>\n<parameter=x>\nhello"));
    }

    // Large array maxItems wraps a >kMaxRepetition group in (...)? and must parse cleanly
    for (const char* schema_json : {
             R"({"type":"array","items":{"type":"string"},"maxItems":2000})",
             R"({"type":"array","items":{"type":"string"},"maxItems":2001})",
         }) {
        auto arr = build(schema_json);
        CHECK(arr && ok(arr, "[]") && ok(arr, R"(["a"])") && ok(arr, R"(["a","b"])") && !ok(arr, "[1]"));
    }
}

// Tool-call JSON objects accept keys in any order when not sorted by a top-level sorted_args form:
// declared keys keep their types/enums, additionalProperties still rejects declared names in additional-k,
// required keys are still enforced, and standalone json_schema_to_gbnf stays unchanged.
static void test_unordered_nested_objects() {
    std::string err;
    const std::string tail = "\n</parameter>\n</function>\n</tool_call>";

    // XML parameter holding an open nested object with optional declared properties:
    // emitting an earlier declared key ("feed_method") after later ones ("amount", "unit") must not trap in not_strings.
    const char* open_nested = R"([{"name":"log","parameters":{"type":"object","properties":{
        "event_type":{"type":"string","enum":["feed","note"]},
        "details":{"type":"object","properties":{
            "food":{"type":"string"},
            "feed_method":{"type":"string","enum":["breast","bottle"]},
            "amount":{"type":"number"},
            "unit":{"type":"string","enum":["oz","ml"]}
        },"additionalProperties":true}
    },"required":["event_type","details"]}}])";
    auto g = Grammar::parse(tool_call_gbnf(open_nested, ToolGrammarOptions{}, err), err);
    CHECK(g);
    const std::string head = "<tool_call>\n<function=log>\n<parameter=event_type>\nfeed\n</parameter>\n<parameter=details>\n";
    CHECK(g && call_ok(g, head + R"({"amount": 3, "unit": "oz", "feed_method": "bottle"})" + tail));
    CHECK(g && call_ok(g, head + R"({"feed_method": "bottle", "amount": 3, "unit": "oz"})" + tail));
    CHECK(g && call_ok(g, head + R"({"unit": "oz", "extra": "ok", "amount": 3, "feed_method": "breast"})" + tail));
    CHECK(g && call_ok(g, head + "{}" + tail));
    CHECK(g && !pre(g, head + R"({"amount": 3, "feed_method": "cup")"));   // declared enum still enforced

    // Nested object with both required and optional properties, closed (additionalProperties: false).
    const char* req_nested = R"([{"name":"upd","parameters":{"type":"object","properties":{
        "payload":{"type":"object","properties":{
            "opt1":{"type":"string"},"a":{"type":"integer"},"b":{"type":"integer"},"opt2":{"type":"boolean"}
        },"required":["a","b"],"additionalProperties":false}
    },"required":["payload"]}}])";
    auto gr = Grammar::parse(tool_call_gbnf(req_nested, ToolGrammarOptions{}, err), err);
    CHECK(gr);
    const std::string rhead = "<tool_call>\n<function=upd>\n<parameter=payload>\n";
    CHECK(gr && call_ok(gr, rhead + R"({"b":2,"a":1})" + tail));
    CHECK(gr && call_ok(gr, rhead + R"({"opt2":true,"b":2,"opt1":"x","a":1})" + tail));
    CHECK(gr && !call_ok(gr, rhead + R"({"opt1":"x","b":2})" + tail));     // missing required "a"
    CHECK(gr && !pre(gr, rhead + R"({"b":2,"a":"bad")"));                  // wrong type
    CHECK(gr && !pre(gr, rhead + R"({"b":2,"a":1,"nope":1)"));             // closed rejects undeclared key

    // Nested object inside an array and through $defs/$ref.
    const char* ref_nested = R"([{"name":"batch","parameters":{"type":"object",
        "$defs":{"item":{"type":"object","properties":{"x":{"type":"integer"},"y":{"type":"integer"}},"required":["x"]}},
        "properties":{"items":{"type":"array","items":{"$ref":"#/$defs/item"}}},"required":["items"]}}])";
    auto gf = Grammar::parse(tool_call_gbnf(ref_nested, ToolGrammarOptions{}, err), err);
    CHECK(gf);
    const std::string fhead = "<tool_call>\n<function=batch>\n<parameter=items>\n";
    CHECK(gf && call_ok(gf, fhead + R"([{"y":2,"x":1},{"x":3,"y":4}])" + tail));
    CHECK(gf && !call_ok(gf, fhead + R"([{"y":2}])" + tail));

    // json_args with sorted_args (Inkling 2): top-level keys stay strictly sorted (#1159),
    // while nested object values accept keys in any order (dictsort applies only at top level).
    const ToolForm saved = tool_form();
    ToolForm f;
    f.call_open = "<|m|>"; f.call_close = "<|e|>"; f.fn_mid = "<|j|>{\"name\":{name},\"args\":"; f.fn_close = "}";
    f.json_args = true;
    f.sorted_args = true;
    set_tool_form(f);
    auto sg = Grammar::parse(tool_call_gbnf(open_nested, ToolGrammarOptions{}, err), err);
    CHECK(sg);
    const std::string s = "<|m|>log<|j|>{\"name\":\"log\",\"args\":";
    CHECK(sg && call_ok(sg, s + R"({"details":{"amount":3,"unit":"oz","feed_method":"bottle"},"event_type":"feed"}}<|e|>)"));
    CHECK(sg && !pre(sg, s + R"({"event_type":"feed","details")"));        // top-level still sorted
    set_tool_form(saved);
}

// Required keys come in any order up to ToolGrammarOptions::max_permute, in a JSON arguments object and in a nested one.
// In a fixed order the closing quote of a declared key written early is refused, and an open object lets the model go on
// writing that key as an undeclared one.
static void test_required_key_order() {
    const ToolForm saved = tool_form();
    std::string err;
    auto schema = [](int n) {   // n required strings a, b, ... and an optional integer, open to undeclared keys
        std::string props, required;
        for (int i = 0; i < n; ++i) {
            const std::string key = std::string("\"") + (char) ('a' + i) + "\"";
            props += key + R"(:{"type":"string"},)";
            required += (i ? "," : "") + key;
        }
        return R"({"type":"object","properties":{)" + props + R"("opt":{"type":"integer"}},"required":[)" + required +
               R"(],"additionalProperties":true})";
    };
    auto object = [](const std::string& keys) {
        std::string o;
        for (char k : keys) o += (o.empty() ? "{\"" : ", \"") + std::string(1, k) + "\": \"v\"";
        return o + "}";
    };
    auto tool = [&](const std::string& params, const ToolGrammarOptions& opt) {
        return Grammar::parse(tool_call_gbnf(R"([{"name":"t","parameters":)" + params + "}]", opt, err), err);
    };

    ToolForm f;
    f.call_open = "[CALL]"; f.fn_mid = "[ARGS]"; f.json_args = true;
    set_tool_form(f);
    const std::string head = "[CALL]t[ARGS]";
    auto g5 = tool(schema(5), ToolGrammarOptions{});
    CHECK(g5 && call_ok(g5, head + object("abcde")) && call_ok(g5, head + object("edcba")));
    CHECK(g5 && call_ok(g5, head + object("cabed")) && pre(g5, head + "{\"e\":"));
    CHECK(g5 && call_ok(g5, head + R"({"e": "v", "opt": 1, "d": "v", "x": [], "c": "v", "b": "v", "a": "v"})"));
    CHECK(g5 && !call_ok(g5, head + object("edcb")) && !pre(g5, head + R"({"e": "v", "e")"));   // each once
    auto g6 = tool(schema(6), ToolGrammarOptions{});
    CHECK(g6 && call_ok(g6, head + object("fedcba")) && !call_ok(g6, head + object("fedcb")));
    // past max_permute the declared order
    auto g7 = tool(schema(7), ToolGrammarOptions{});
    CHECK(g7 && call_ok(g7, head + object("abcdefg")) && !pre(g7, head + "{\"g\":"));
    ToolGrammarOptions one;
    one.max_permute = 1;
    auto g1 = tool(schema(2), one);
    CHECK(g1 && call_ok(g1, head + object("ab")) && !pre(g1, head + "{\"b\":"));

    set_test_tool_form();
    auto gn = tool(R"({"type":"object","properties":{"o":)" + schema(5) + R"(},"required":["o"]})", ToolGrammarOptions{});
    const std::string nhead = "<tool_call>\n<function=t>\n<parameter=o>\n";
    const std::string tail = "\n</parameter>\n</function>\n</tool_call>";
    CHECK(gn && call_ok(gn, nhead + object("edcba") + tail) && !call_ok(gn, nhead + object("edcb") + tail));
    set_tool_form(saved);
}

static void test_tool_choice_and_schema_regressions() {
    std::string err;

    // Object-form tool_choice sets must_call / returns empty grammar for none, matching string forms.
    {
        const char* tools = R"("tools":[{"type":"function","function":{"name":"ping"}},{"type":"function","function":{"name":"pong"}}]})";
        auto req = [&](const char* choice) {
            err.clear();
            return grammar_from_request(std::string(R"({"kind":"tools","tool_choice":)") + choice + "," + tools, err);
        };
        auto s_auto = req(R"("auto")");
        CHECK(s_auto.grammar && err.empty() && !s_auto.must_call);
        auto o_auto = req(R"({"type":"auto"})");
        CHECK(o_auto.grammar && err.empty() && !o_auto.must_call);
        auto s_none = req(R"("none")");
        CHECK(!s_none.grammar && err.empty());
        auto o_none = req(R"({"type":"none"})");
        CHECK(!o_none.grammar && err.empty());
        auto s_req = req(R"("required")");
        CHECK(s_req.grammar && err.empty() && s_req.must_call);
        auto o_any = req(R"({"type":"any"})");
        CHECK(o_any.grammar && err.empty() && o_any.must_call);
        auto o_req = req(R"({"type":"required"})");
        CHECK(o_req.grammar && err.empty() && o_req.must_call);
        auto o_tool = req(R"({"type":"tool","name":"pong"})");
        CHECK(o_tool.grammar && err.empty() && o_tool.must_call);
        if (o_tool.grammar) {
            GrammarState st(o_tool.grammar, o_tool.triggers);
            CHECK(!st.allows("<tool_call>\n<function=ping>") && st.allows("<tool_call>\n<function=pong>"));
        }
        auto o_fn = req(R"({"type":"function","function":{"name":"pong"}})");
        CHECK(o_fn.grammar && err.empty() && o_fn.must_call);
        if (o_fn.grammar) {
            GrammarState st(o_fn.grammar, o_fn.triggers);
            CHECK(!st.allows("<tool_call>\n<function=ping>") && st.allows("<tool_call>\n<function=pong>"));
        }
    }

    // Negative maximum-only integer schemas forbid JSON leading zeros.
    {
        auto ok = [&](const char* schema, const char* text) {
            err.clear();
            auto g = Grammar::parse(json_schema_to_gbnf(schema, err), err);
            if (!g) return false;
            GrammarState st(g);
            return st.accept(text) && st.accepting();
        };
        const char* max_neg5 = R"({"type":"integer","maximum":-5})";
        for (const char* v : {"-5", "-10", "-999"}) CHECK(ok(max_neg5, v));
        for (const char* v : {"-0", "-00", "-01", "-04", "-05", "-4", "5"}) CHECK(!ok(max_neg5, v));
        const char* max_neg1 = R"({"type":"integer","maximum":-1})";
        for (const char* v : {"-1", "-10"}) CHECK(ok(max_neg1, v));
        for (const char* v : {"-0", "-01", "0"}) CHECK(!ok(max_neg1, v));
        const char* max_neg25 = R"({"type":"integer","maximum":-25})";
        for (const char* v : {"-25", "-100"}) CHECK(ok(max_neg25, v));
        for (const char* v : {"-000", "-025", "-24"}) CHECK(!ok(max_neg25, v));
    }

    // A property that merges the object it sits in expands without end and is refused, with one error for all of them.
    // The same allOf may be open twice while a $ref gets its name.
    {
        auto merging = [](const std::string& ref) {
            const std::string all = R"({"allOf":[{"$ref":")" + ref + R"("},{"type":"object","properties":{"z":{"type":"integer"}}}]})";
            return R"({"type":"object","properties":{"x":)" + all + R"(,"y":)" + all + "}}";
        };
        auto refused = [&](const std::string& schema) {
            err.clear();
            const std::string cyclic = "Cyclic $ref in allOf";
            return json_schema_to_gbnf(schema, err).empty() && err.find(cyclic) != std::string::npos &&
                   err.find(cyclic) == err.rfind(cyclic);
        };
        CHECK(refused(R"({"$ref":"#/$defs/n","$defs":{"n":)" + merging("#/$defs/n") + "}}"));
        CHECK(refused(merging("#")));
        auto twice = build(R"({"allOf":[{"$ref":"#/$defs/d"},{"type":"object","properties":{"q":{"type":"integer"}}}],"$defs":{"d":{
            "type":"object","properties":{"x":{"allOf":[{"type":"object","properties":{"k":{"$ref":"#/$defs/d"}}},
                                                        {"type":"object","properties":{"z":{"type":"integer"}}}]}}}}})");
        CHECK(twice && ok(twice, R"({"x":{"k":{"x":{"k":{},"z":1}},"z":2},"q":1})") && !pre(twice, R"({"x":{"k":{"x":{"k":1)"));
    }

    // A property whose rule name equals a built-in one after sanitizing leaves the built-in rule in place.
    {
        const char* optional_text = R"({"anyOf":[{"type":"string"},{"type":"null"}]})";
        auto two = [&](const std::string& name, const std::string& second) {
            return build(R"({"type":"object","properties":{")" + name + "\":" + optional_text + R"(,"b":)" + second +
                         R"(},"required":[")" + name + R"(","b"]})");
        };
        auto d = two("date_time", R"({"type":"string","format":"date-time"})");
        CHECK(d && ok(d, R"({"date_time":"x","b":"2026-01-02T03:04:05Z"})") && !pre(d, R"({"date_time":"x","b":"")"));
        auto n = two("decimal_part", R"({"type":"number"})");
        CHECK(n && ok(n, R"({"decimal_part":"x","b":1.5})") && !pre(n, R"({"decimal_part":"x","b":1.")"));
        auto i = two("integral_part", R"({"type":"integer"})");
        CHECK(i && ok(i, R"({"integral_part":"x","b":15})") && !pre(i, R"({"integral_part":"x","b":")"));
    }

    // json_schema + tools uses tool_form().trigger_pattern when set, leaving drafts before <|message|> untriggered.
    {
        const ToolForm saved_tf = tool_form();
        const ReplyForm saved_rf = reply_form();
        ToolForm tf;
        tf.call_open = "<atem:function_calls>\n";
        tf.call_close = "</atem:function_calls>";
        tf.fn_open = "<atem:invoke name=\"";
        tf.fn_mid = "\">\n";
        tf.fn_close = "</atem:invoke>\n";
        tf.param_open = "<atem:parameter name=\"";
        tf.param_mid_text = tf.param_mid_value = "\">";
        tf.param_close = "</atem:parameter>\n";
        tf.text_end = "</atem:parameter>";
        tf.trigger = "<atem:function_calls>";
        tf.trigger_pattern = "<\\|message\\|>\\n?(<atem:function_calls>)";
        tf.call_head = " to=";
        tf.call_join = "<|eom|><|start|>assistant to=";
        tf.call_join_end = "<|message|>";
        ReplyForm rf;
        rf.answer_header = " to=user<|message|>";
        set_tool_form(tf);
        set_reply_form(rf);
        err.clear();
        const char* req =
            R"({"kind":"json_schema","schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]},"tools":[{"type":"function","function":{"name":"fact"}}]})";
        auto r = grammar_from_request(req, err);
        CHECK(r.grammar && err.empty() && r.triggers.words.size() == 1 && r.triggers.words[0] == " to=user<|message|>" &&
              r.triggers.patterns.size() == 1 && r.triggers.patterns[0] == tf.trigger_pattern && r.triggers.once);
        if (r.grammar) {
            GrammarState draft(r.grammar, r.triggers);
            CHECK(draft.accept(" to=self<|message|>plan <atem:function_calls>\n<atem:invoke name=\"bogus\">\n</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant") &&
                  !draft.active());
            CHECK(draft.accept(" to=user<|message|>") && draft.active());
            CHECK(draft.accept(R"({"ok":true})") && draft.accepting());
            GrammarState real(r.grammar, r.triggers);
            CHECK(real.accept(" to=fact<|message|>\n") && !real.active());
            CHECK(real.accept("<atem:function_calls>\n") && real.active());
            CHECK(!real.allows("<atem:invoke name=\"bogus\">\n"));
            CHECK(real.accept("<atem:invoke name=\"fact\">\n</atem:invoke>\n</atem:function_calls>") && real.accepting());
        }
        set_tool_form(saved_tf);
        set_reply_form(saved_rf);
    }
}
