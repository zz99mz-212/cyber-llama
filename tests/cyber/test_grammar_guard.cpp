// Standalone C++17 unit test for cyber_llama::grammar_guard (R134).
// Zero external test framework or JSON library dependencies.
//
// SYNTHETIC FIXTURES ONLY: this exercises the deterministic grammar/schema
// state machine. It is not a live model, sampler or server integration claim.

#include "cyber_llama/grammar_guard.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::grammar_guard;

bool is_ws(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

bool is_digit(char c) {
    return c >= '0' && c <= '9';
}

// Independent, deliberately straightforward recursive-descent JSON validator
// used only as a cross-check oracle for complete synthetic fixtures. It mirrors
// the documented policy: strict JSON subset, escaped surrogate pairs checked,
// raw control bytes rejected, no trailing commas.
struct RefJson {
    std::string_view s;
    size_t i = 0;
    size_t max_depth = 64;

    explicit RefJson(std::string_view text) : s(text) {}

    void ws() {
        while (i < s.size() && is_ws(s[i])) ++i;
    }

    bool hex4(uint32_t & out) {
        if (i + 4 > s.size()) return false;
        out = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s[i++];
            uint32_t v = 0;
            if (c >= '0' && c <= '9') v = static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v = static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v = static_cast<uint32_t>(c - 'A' + 10);
            else return false;
            out = (out << 4) | v;
        }
        return true;
    }

    bool string() {
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        bool high_pending = false;
        while (i < s.size()) {
            const unsigned char c = static_cast<unsigned char>(s[i++]);
            if (high_pending) {
                if (c != '\\') return false;
                if (i >= s.size() || s[i] != 'u') return false;
                ++i;
                uint32_t cp = 0;
                if (!hex4(cp)) return false;
                if (cp < 0xdc00 || cp > 0xdfff) return false;
                high_pending = false;
                continue;
            }
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= s.size()) return false;
                const char e = s[i++];
                if (e == 'u') {
                    uint32_t cp = 0;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xd800 && cp <= 0xdbff) high_pending = true;
                    else if (cp >= 0xdc00 && cp <= 0xdfff) return false;
                } else if (e == '"' || e == '\\' || e == '/' || e == 'b' ||
                           e == 'f' || e == 'n' || e == 'r' || e == 't') {
                    // ok
                } else {
                    return false;
                }
                continue;
            }
            if (c < 0x20) return false;
        }
        return false;
    }

    bool number() {
        if (i < s.size() && s[i] == '-') ++i;
        if (i >= s.size()) return false;
        if (s[i] == '0') {
            ++i;
        } else if (s[i] >= '1' && s[i] <= '9') {
            ++i;
            while (i < s.size() && is_digit(s[i])) ++i;
        } else {
            return false;
        }
        if (i < s.size() && s[i] == '.') {
            ++i;
            if (i >= s.size() || !is_digit(s[i])) return false;
            while (i < s.size() && is_digit(s[i])) ++i;
        }
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            ++i;
            if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
            if (i >= s.size() || !is_digit(s[i])) return false;
            while (i < s.size() && is_digit(s[i])) ++i;
        }
        return true;
    }

    bool literal(std::string_view text) {
        if (s.substr(i, text.size()) != text) return false;
        i += text.size();
        return true;
    }

    bool value(size_t depth) {
        ws();
        if (i >= s.size()) return false;
        const char c = s[i];
        if (c == '{') return object(depth);
        if (c == '[') return array(depth);
        if (c == '"') return string();
        if (c == '-' || is_digit(c)) return number();
        if (c == 't') return literal("true");
        if (c == 'f') return literal("false");
        if (c == 'n') return literal("null");
        return false;
    }

    bool object(size_t depth) {
        if (depth > max_depth) return false;
        ++i; // {
        ws();
        if (i < s.size() && s[i] == '}') {
            ++i;
            return true;
        }
        for (;;) {
            if (!string()) return false;
            ws();
            if (i >= s.size() || s[i] != ':') return false;
            ++i;
            if (!value(depth + 1)) return false;
            ws();
            if (i < s.size() && s[i] == ',') {
                ++i;
                ws();
                continue;
            }
            if (i < s.size() && s[i] == '}') {
                ++i;
                return true;
            }
            return false;
        }
    }

    bool array(size_t depth) {
        if (depth > max_depth) return false;
        ++i; // [
        ws();
        if (i < s.size() && s[i] == ']') {
            ++i;
            return true;
        }
        for (;;) {
            if (!value(depth + 1)) return false;
            ws();
            if (i < s.size() && s[i] == ',') {
                ++i;
                ws();
                continue;
            }
            if (i < s.size() && s[i] == ']') {
                ++i;
                return true;
            }
            return false;
        }
    }

    bool valid() {
        i = 0;
        ws();
        if (!value(1)) return false;
        ws();
        return i == s.size();
    }
};

Result run_stream(const Schema & schema, std::string_view input,
                  Limits limits = Limits()) {
    GrammarGuard guard(schema, limits);
    Result result = guard.feed(input);
    if (!result.ok()) return result;
    return guard.finish();
}

bool accepts(const Schema & schema, std::string_view input,
             Limits limits = Limits()) {
    return run_stream(schema, input, limits).ok();
}

void expect_status(const Result & result, Status expected,
                   const std::string & label) {
    CHECK_MSG(result.status == expected,
              label + ": got " + status_name(result.status) + " (" +
                  result.reason + ")");
    CHECK_MSG(result.reason == status_reason(expected),
              label + ": reason " + result.reason);
}

bool feed_split(GrammarGuard & guard, std::string_view input,
                const std::vector<size_t> & cuts) {
    size_t pos = 0;
    for (size_t cut : cuts) {
        if (cut > input.size() || cut < pos) break;
        if (!guard.feed(input.substr(pos, cut - pos)).ok()) return false;
        pos = cut;
    }
    return guard.feed(input.substr(pos)).ok();
}

// ---- tests -----------------------------------------------------------------

void test_status_tokens() {
    CHECK(std::string(status_reason(Status::Ok)) == "OK");
    CHECK(std::string(status_reason(Status::Truncated)) ==
          "NODATA:truncated-input");
    CHECK(std::string(status_reason(Status::Unsupported)) ==
          "NODATA:unsupported-schema");
    CHECK(std::string(status_reason(Status::Invalid)) ==
          "RED:invalid-transition");
    CHECK(std::string(status_reason(Status::SchemaMismatch)) ==
          "RED:schema-mismatch");
    CHECK(std::string(status_reason(Status::LimitExceeded)) ==
          "RED:limit-exceeded");
    CHECK(status_is_nodata(Status::Truncated));
    CHECK(status_is_nodata(Status::Unsupported));
    CHECK(!status_is_nodata(Status::Invalid));
    CHECK(status_is_red(Status::Invalid));
    CHECK(status_is_red(Status::SchemaMismatch));
    CHECK(status_is_red(Status::LimitExceeded));
    CHECK(!status_is_red(Status::Truncated));
}

void test_sha256_vectors() {
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("The quick brown fox jumps over the lazy dog") ==
          "d7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592");
}

void test_valid_json() {
    const char * valid[] = {
        "null", "true", "false", "0", "-0", "12", "-12", "1.25", "1e3",
        "1E-3", "-0.5e+2", "[]", "{}", "[1,2,3]", R"({"a":1})",
        R"({ "a" : [ true, null, "x" ] })", " [[[]]] ", "\t\r\n 7 \n",
    };
    for (const char * text : valid) {
        CHECK_MSG(accepts(Schema::any(), text),
                  std::string("expected valid: ") + text);
    }
}

void test_invalid_json() {
    const char * invalid[] = {
        "", " ", "[", "{", "[1,]", R"({"a":1,})", R"({"a" 1})",
        R"({"a":})", "[,1]", "[1 2]", "tru", "truex", "01", "-", "1.",
        "1e", "1e+", "+1", ".5", "NaN", "Infinity", "'a'", R"("abc)",
        R"("\q")", R"("\u12")", R"("\ud83d")", R"("\ude00")",
        R"("\ud83d\u0041")", "{} {}", "[1]]", R"({"a":1}})", "[1,2,]",
        R"("\uD800")", R"("\uDC00")", "1 2", "-01", "0x10", "--1",
        "[true fals]", R"({,})", R"({"a":1 "b":2})",
    };
    for (const char * text : invalid) {
        CHECK_MSG(!accepts(Schema::any(), text),
                  std::string("expected invalid: ") + text);
    }
    CHECK_MSG(!accepts(Schema::any(), std::string("\"a\nb\"")),
              "raw newline in string");
}

void test_typed_rejections() {
    expect_status(run_stream(Schema::any(), "[1,]"), Status::Invalid, "[1,]");
    expect_status(run_stream(Schema::any(), "01"), Status::Invalid, "01");
    expect_status(run_stream(Schema::any(), R"("\q")"), Status::Invalid,
                  "bad escape");
    expect_status(run_stream(Schema::any(), R"({"a":1,})"), Status::Invalid,
                  "object trailing comma");
    expect_status(run_stream(Schema::any(), "truex"), Status::Invalid,
                  "trailing root content");
    expect_status(run_stream(Schema::any(), "[1 2]"), Status::Invalid,
                  "missing comma");

    const Result invalid = run_stream(Schema::any(), "[1,]");
    CHECK(status_is_red(invalid.status));
    CHECK(!invalid.ok());
    CHECK(!invalid.complete);
}

void test_unicode_and_escapes() {
    const char * valid[] = {
        R"("")", R"("a\"b")", R"("\\")", R"("\/")", R"("\b\f\n\r\t")",
        R"("\u0041")", R"("\u00e9")", R"("\ud83d\ude00")", R"("\u0000")",
        "\"é\"", // raw UTF-8 bytes are passed through (not Unicode-validated)
    };
    for (const char * text : valid) {
        CHECK_MSG(accepts(Schema::any(), text),
                  std::string("expected valid string: ") + text);
    }

    const char * invalid[] = {
        R"("\ud83d")",          // lone high surrogate
        R"("\ude00")",          // lone low surrogate
        R"("\ud83d\u0041")",    // high then non-low
        R"("\ud83d\n")",        // high then non-\u escape
        R"("\u12g4")",          // non-hex
        R"("\q")",              // unknown escape
        R"("\uD800\uD800")",    // high then high
    };
    for (const char * text : invalid) {
        CHECK_MSG(!accepts(Schema::any(), text),
                  std::string("expected invalid string: ") + text);
    }
}

void test_depth_caps() {
    Limits limits;
    limits.max_depth = 3;
    CHECK(accepts(Schema::any(), "[[[1]]]", limits));
    CHECK(accepts(Schema::any(), R"({"a":{"b":[]}})", limits));
    expect_status(run_stream(Schema::any(), "[[[[1]]]]", limits),
                  Status::LimitExceeded, "depth 4");

    Limits zero;
    zero.max_depth = 0;
    CHECK(accepts(Schema::any(), "1", zero));
    expect_status(run_stream(Schema::any(), "[]", zero),
                  Status::LimitExceeded, "container at depth 0");
}

void test_length_caps() {
    Limits input;
    input.max_input_bytes = 8;
    CHECK(accepts(Schema::any(), "12345678", input));
    const Result over_input = run_stream(Schema::any(), "123456789", input);
    expect_status(over_input, Status::LimitExceeded, "input cap");
    CHECK(over_input.position == 8);

    Limits str;
    str.max_string_bytes = 4;
    CHECK(accepts(Schema::any(), R"("abcd")", str));
    expect_status(run_stream(Schema::any(), R"("abcde")", str),
                  Status::LimitExceeded, "string cap");

    Limits key;
    key.max_key_bytes = 2;
    CHECK(accepts(Schema::any(), R"({"ab":1})", key));
    expect_status(run_stream(Schema::any(), R"({"abc":1})", key),
                  Status::LimitExceeded, "key cap");

    Limits number;
    number.max_number_bytes = 3;
    CHECK(accepts(Schema::any(), "123", number));
    expect_status(run_stream(Schema::any(), "1234", number),
                  Status::LimitExceeded, "number cap");

    Limits array;
    array.max_array_items = 2;
    CHECK(accepts(Schema::any(), "[1,2]", array));
    expect_status(run_stream(Schema::any(), "[1,2,3]", array),
                  Status::LimitExceeded, "array item cap");

    Limits object;
    object.max_object_fields = 1;
    CHECK(accepts(Schema::any(), R"({"a":1})", object));
    expect_status(run_stream(Schema::any(), R"({"a":1,"b":2})", object),
                  Status::LimitExceeded, "object field cap");

    Limits token;
    token.max_token_bytes = 2;
    GrammarGuard guard(Schema::any(), token);
    CHECK(guard.allows("12"));
    CHECK(!guard.allows("123"));
}

void test_truncation_is_typed_nodata() {
    const char * truncated[] = {
        "", "[1", R"({"a":)", R"("abc)", "tru", "1e", R"("\u12)", "-",
    };
    for (const char * text : truncated) {
        GrammarGuard guard(Schema::any());
        const Result fed = guard.feed(text);
        CHECK_MSG(fed.ok(), std::string("prefix should feed: ") + text);
        const Result done = guard.finish();
        expect_status(done, Status::Truncated, std::string("truncated: ") + text);
        CHECK(status_is_nodata(done.status));
        CHECK(!status_is_red(done.status));
        CHECK(!done.complete);
    }

    // A truncated result is not sticky: more input can complete the value.
    GrammarGuard guard(Schema::any());
    CHECK(guard.feed("[1").ok());
    expect_status(guard.finish(), Status::Truncated, "open array");
    CHECK(guard.feed(",2]").ok());
    CHECK(guard.finish().ok());
    CHECK(guard.complete());
}

Schema person_schema() {
    Schema tags = Schema::array_of(Schema::string());
    tags.set_items_bounds(1, 3);
    Schema meta = Schema::object();
    meta.set_allow_unknown_fields(true);

    Schema person = Schema::object();
    person.add_field("name", Schema::string(), true);
    person.add_field("age", Schema::integer(), false);
    person.add_field("kind", Schema::enumeration({"user", "admin"}), true);
    person.add_field("tags", tags, false);
    person.add_field("meta", meta, false);
    return person;
}

void test_schema_constraints() {
    const Schema person = person_schema();
    const char * valid[] = {
        R"({"name":"ada","kind":"user"})",
        R"({"name":"ada","age":36,"kind":"admin","tags":["x","y"],"meta":{"role":1}})",
        R"({"age":1,"name":"a","kind":"user"})",
        R"({"name":"a","kind":"user","meta":{"anything":"ok"}})",
    };
    for (const char * text : valid) {
        CHECK_MSG(accepts(person, text),
                  std::string("expected schema-valid: ") + text);
    }

    const char * invalid[] = {
        R"({"name":"ada"})",                                  // missing kind
        R"({"name":"ada","kind":"user","age":"old"})",          // wrong type
        R"({"name":"ada","kind":"user","extra":1})",            // unknown field
        R"({"name":"a","name":"b","kind":"user"})",             // duplicate key
        R"({"name":"a","kind":"root"})",                        // enum miss
        R"({"name":"a","kind":"user","age":1.5})",              // integer miss
        R"({"name":"a","kind":"user","tags":[]})",              // too few tags
        R"({"name":"a","kind":"user","tags":["1","2","3","4"]})", // too many
        R"({"name":"a","kind":"user","meta":1})",               // wrong meta type
        R"({})",                                               // all required
        R"({"name":"a","kind":1})",                             // enum gets number
    };
    for (const char * text : invalid) {
        const Result result = run_stream(person, text);
        expect_status(result, Status::SchemaMismatch,
                      std::string("schema-invalid: ") + text);
    }
}

void test_unsupported_schema() {
    Schema unknown;
    unknown.type = static_cast<SchemaType>(200);
    GrammarGuard guard(unknown);
    CHECK(!guard.schema_supported());
    expect_status(guard.feed("null"), Status::Unsupported, "unknown type");
    expect_status(guard.finish(), Status::Unsupported, "unknown type finish");
    const std::vector<bool> mask = guard.mask({""});
    CHECK(mask.size() == 1 && !mask[0]);

    Schema empty_enum = Schema::enumeration({});
    CHECK(!GrammarGuard(empty_enum).schema_supported());

    Schema duplicate = Schema::object();
    duplicate.add_field("a", Schema::any());
    duplicate.add_field("a", Schema::any());
    CHECK(!GrammarGuard(duplicate).schema_supported());

    Schema misaligned = Schema::object();
    misaligned.children.push_back(Schema::any()); // no field name
    CHECK(!GrammarGuard(misaligned).schema_supported());

    Schema primitive = Schema::string();
    primitive.enum_values.push_back("x");
    CHECK(!GrammarGuard(primitive).schema_supported());

    Schema leaf = Schema::object();
    Schema mid = Schema::object();
    mid.add_field("leaf", leaf);
    Schema root = Schema::object();
    root.add_field("mid", mid);

    Limits shallow;
    shallow.max_schema_depth = 1;
    CHECK(!GrammarGuard(root, shallow).schema_supported());

    Limits enough;
    enough.max_schema_depth = 2;
    CHECK(GrammarGuard(root, enough).schema_supported());
}

void test_allow_mask() {
    GrammarGuard guard(Schema::any());
    const std::vector<std::string> candidates = {
        "", "{", "[", "\"", "t", "f", "n", "-", "1", "x", "]", "}",
    };
    const std::vector<bool> mask = guard.mask(candidates);
    CHECK(mask.size() == candidates.size());
    for (size_t i = 0; i < 9; ++i) {
        CHECK_MSG(mask[i], "expected allowed start candidate " + candidates[i]);
    }
    for (size_t i = 9; i < candidates.size(); ++i) {
        CHECK_MSG(!mask[i], "expected masked start candidate " + candidates[i]);
    }

    Schema object = Schema::object();
    object.add_field("a", Schema::integer(), true);
    GrammarGuard typed(object);
    CHECK(typed.feed(R"({"a":)").ok());
    const std::vector<std::string> values = {
        "1", "12", "-", "1.5", "1e", "\"x\"", "}", " ", "1}", "1x",
    };
    const std::vector<bool> value_mask = typed.mask(values);
    CHECK(value_mask[0]);  // 1
    CHECK(value_mask[1]);  // 12
    CHECK(value_mask[2]);  // -
    CHECK(!value_mask[3]); // 1.5: integer schema rejects '.' immediately
    CHECK(!value_mask[4]); // 1e: integer schema rejects exponent
    CHECK(!value_mask[5]); // string is not an integer
    CHECK(!value_mask[6]); // '}' cannot start a value
    CHECK(value_mask[7]);  // whitespace
    CHECK(value_mask[8]);  // 1} completes the object
    CHECK(!value_mask[9]); // trailing junk

    const std::string before = typed.state_sha256();
    (void)typed.mask(values);
    CHECK(before == typed.state_sha256()); // mask is pure

    GrammarGuard complete(object);
    CHECK(complete.feed(R"({"a":1})").ok());
    const std::vector<bool> done = complete.mask({"", " ", "x", "{"});
    CHECK(done[0]);
    CHECK(done[1]);
    CHECK(!done[2]);
    CHECK(!done[3]);

    GrammarGuard failed(Schema::any());
    CHECK(!failed.feed("[1,]").ok());
    const std::vector<bool> dead = failed.mask({"", " ", "[", "1"});
    for (bool allowed : dead) CHECK(!allowed);
}

void test_determinism_and_tamper() {
    const std::string doc = R"({"a":[1,true,"x\u00e9"],"b":null})";

    GrammarGuard whole(Schema::any());
    CHECK(whole.feed(doc).ok());
    const std::string sha = whole.state_sha256();
    const std::string serialized = whole.state_serialization();
    CHECK(sha.size() == 64);
    CHECK(sha == whole.state_sha256());

    GrammarGuard bytewise(Schema::any());
    for (char c : doc) {
        CHECK(bytewise.feed(std::string(1, c)).ok());
    }
    CHECK(bytewise.state_sha256() == sha);
    CHECK(bytewise.state_serialization() == serialized);

    GrammarGuard chunked(Schema::any());
    CHECK(feed_split(chunked, doc, {1, 3, 8, 9, 15, 20, 24}));
    CHECK(chunked.state_sha256() == sha);

    const std::string prefix = R"({"a":[1,)";
    GrammarGuard prefix_whole(Schema::any());
    CHECK(prefix_whole.feed(prefix).ok());
    GrammarGuard prefix_bytes(Schema::any());
    for (char c : prefix) CHECK(prefix_bytes.feed(std::string(1, c)).ok());
    CHECK(prefix_whole.state_sha256() == prefix_bytes.state_sha256());

    std::string tampered = doc;
    tampered[tampered.find('x')] = 'y';
    GrammarGuard other(Schema::any());
    CHECK(other.feed(tampered).ok());
    CHECK(other.state_sha256() != sha);

    Schema object = Schema::object();
    object.add_field("a", Schema::integer(), true);
    GrammarGuard typed(object);
    CHECK(typed.feed(R"({"a":1})").ok());
    GrammarGuard untyped(Schema::any());
    CHECK(untyped.feed(R"({"a":1})").ok());
    CHECK(typed.state_sha256() != untyped.state_sha256());

    GrammarGuard fail1(Schema::any());
    GrammarGuard fail2(Schema::any());
    CHECK(!fail1.feed("[1,]").ok());
    CHECK(!fail2.feed("[1,]").ok());
    CHECK(fail1.state_sha256() == fail2.state_sha256());

    GrammarGuard fail3(Schema::any());
    CHECK(!fail3.feed("[1,2]x").ok());
    CHECK(fail3.state_sha256() != fail1.state_sha256());
}

void test_reference_cross_check() {
    const std::vector<std::string> fixtures = {
        "null", "true", "false", "0", "-0", "12", "-12", "1.25", "1e3",
        "1E-3", "-0.5e+2", R"("")", R"("abc")", R"("a\nb")", R"("\u0041")",
        R"("\ud83d\ude00")", "\"é\"", "[]", "{}", "[1,2,3]", R"({"a":1})",
        R"({ "a" : [ true, null, "x" ] })", " [[[]]] ", R"("\u0000")",
        "", " ", "[", "{", "[1,]", R"({"a":1,})", R"({"a" 1})",
        R"({"a":})", "[,1]", "[1 2]", "tru", "truex", "01", "-", "1.",
        "1e", "1e+", "+1", ".5", "NaN", "Infinity", "'a'", R"("abc)",
        R"("\q")", R"("\u12")", R"("\ud83d")", R"("\ude00")",
        R"("\ud83d\u0041")", "{} {}", "[1]]", R"({"a":1}})", "[1,2,]",
        R"("\uD800")", R"("\uDC00")", "1 2", "-01", "0x10", "--1",
        "[true fals]",
    };

    for (const std::string & fixture : fixtures) {
        RefJson reference(fixture);
        const bool ref_valid = reference.valid();
        const bool guard_valid = accepts(Schema::any(), fixture);
        CHECK_MSG(guard_valid == ref_valid,
                  "reference mismatch for fixture: [" + fixture + "] ref=" +
                      (ref_valid ? "true" : "false") + " guard=" +
                      (guard_valid ? "true" : "false"));
    }
}

} // namespace

int main() {
    test_status_tokens();
    test_sha256_vectors();
    test_valid_json();
    test_invalid_json();
    test_typed_rejections();
    test_unicode_and_escapes();
    test_depth_caps();
    test_length_caps();
    test_truncation_is_typed_nodata();
    test_schema_constraints();
    test_unsupported_schema();
    test_allow_mask();
    test_determinism_and_tamper();
    test_reference_cross_check();

    std::printf("grammar_guard tests: %d passed, %d failed\n", g_tr.passed,
                g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
