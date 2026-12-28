// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama R&D lane w13_nextgen_p2t2 addition
// (module tool_loop_exec_runtime; rights MIT-llama-fork; base LICENSE MIT,
// NOTICE.cyber.md). Original clean-room implementation for deterministic
// executable tool-loop R&D. Classical CPU only; no live-model claim here.

#include "cyber_llama/tool_loop_exec_runtime.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstdio>
#include <tuple>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

namespace cyber_llama {
namespace tool_loop_exec {

Rng::Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
uint64_t Rng::next() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
uint32_t Rng::below(uint32_t n) { return n ? static_cast<uint32_t>(next() % n) : 0; }

uint64_t fnv1a64(const std::string & s) {
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t lexical_token_units(const std::string & text) {
    uint64_t n = 0;
    bool in_alnum = false;
    for (unsigned char c : text) {
        if (std::isalnum(c) || c == '_') {
            if (!in_alnum) {
                ++n;
                in_alnum = true;
            }
        } else if (std::isspace(c)) {
            in_alnum = false;
        } else {
            ++n;
            in_alnum = false;
        }
    }
    return n;
}

// ----------------------------- JSON -----------------------------------------
const JsonVal * JsonVal::find(const std::string & key) const {
    if (type != Obj) return nullptr;
    for (const auto & kv : obj)
        if (kv.first == key) return &kv.second;
    return nullptr;
}

namespace {
struct JsonParser {
    const std::string & s;
    size_t p = 0;
    std::string err;
    explicit JsonParser(const std::string & text) : s(text) {}
    void ws() {
        while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
    }
    bool parse_str(std::string * out) {
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        std::string r;
        while (p < s.size()) {
            char c = s[p++];
            if (c == '"') {
                *out = r;
                return true;
            }
            if (c == '\\') {
                if (p >= s.size()) return false;
                char e = s[p++];
                switch (e) {
                    case '"': r.push_back('"'); break;
                    case '\\': r.push_back('\\'); break;
                    case '/': r.push_back('/'); break;
                    case 'n': r.push_back('\n'); break;
                    case 't': r.push_back('\t'); break;
                    case 'r': r.push_back('\r'); break;
                    default: return false;
                }
            } else if (static_cast<unsigned char>(c) < 0x20) {
                return false;
            } else {
                r.push_back(c);
            }
        }
        return false;
    }
    bool parse_val(JsonVal * out, int depth = 0) {
        if (depth > 32) { err = "depth"; return false; }
        ws();
        if (p >= s.size()) { err = "eof"; return false; }
        char c = s[p];
        if (c == '{') {
            ++p;
            out->type = JsonVal::Obj;
            ws();
            if (p < s.size() && s[p] == '}') { ++p; return true; }
            while (true) {
                ws();
                std::string key;
                if (!parse_str(&key)) { err = "key"; return false; }
                ws();
                if (p >= s.size() || s[p] != ':') { err = "colon"; return false; }
                ++p;
                JsonVal v;
                if (!parse_val(&v, depth + 1)) return false;
                out->obj.emplace_back(std::move(key), std::move(v));
                ws();
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == '}') { ++p; return true; }
                err = "obj_sep";
                return false;
            }
        }
        if (c == '[') {
            ++p;
            out->type = JsonVal::Arr;
            ws();
            if (p < s.size() && s[p] == ']') { ++p; return true; }
            while (true) {
                JsonVal v;
                if (!parse_val(&v, depth + 1)) return false;
                out->arr.push_back(std::move(v));
                ws();
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == ']') { ++p; return true; }
                err = "arr_sep";
                return false;
            }
        }
        if (c == '"') {
            out->type = JsonVal::Str;
            if (!parse_str(&out->str)) { err = "string"; return false; }
            return true;
        }
        if (s.compare(p, 4, "true") == 0) { p += 4; out->type = JsonVal::Bool; out->b = true; return true; }
        if (s.compare(p, 5, "false") == 0) { p += 5; out->type = JsonVal::Bool; out->b = false; return true; }
        if (s.compare(p, 4, "null") == 0) { p += 4; out->type = JsonVal::Null; return true; }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            size_t start = p;
            if (s[p] == '-') ++p;
            if (p >= s.size() || !std::isdigit(static_cast<unsigned char>(s[p]))) {
                err = "number"; return false;
            }
            while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) ++p;
            if (p < s.size() && (s[p] == '.' || s[p] == 'e' || s[p] == 'E')) {
                err = "non_integer_number"; return false;
            }
            out->type = JsonVal::Num;
            try {
                out->num = std::stoll(s.substr(start, p - start));
            } catch (...) {
                err = "number_range"; return false;
            }
            return true;
        }
        err = "unexpected";
        return false;
    }
};
} // namespace

bool parse_json_value(const std::string & text, JsonVal * out, std::string * err) {
    JsonParser ps(text);
    JsonVal v;
    if (!ps.parse_val(&v)) {
        if (err) *err = ps.err.empty() ? "parse_error" : ps.err;
        return false;
    }
    ps.ws();
    if (ps.p != text.size()) {
        if (err) *err = "trailing_garbage";
        return false;
    }
    if (out) *out = std::move(v);
    return true;
}

namespace {
void ser_impl(const JsonVal & v, std::string & out, bool sort_keys) {
    switch (v.type) {
        case JsonVal::Null: out += "null"; break;
        case JsonVal::Bool: out += v.b ? "true" : "false"; break;
        case JsonVal::Num: out += std::to_string(v.num); break;
        case JsonVal::Str: {
            out.push_back('"');
            for (char c : v.str) {
                if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
                else if (c == '\n') out += "\\n";
                else out.push_back(c);
            }
            out.push_back('"');
            break;
        }
        case JsonVal::Arr: {
            out.push_back('[');
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out.push_back(',');
                ser_impl(v.arr[i], out, sort_keys);
            }
            out.push_back(']');
            break;
        }
        case JsonVal::Obj: {
            out.push_back('{');
            std::vector<const std::pair<std::string, JsonVal> *> items;
            for (const auto & kv : v.obj) items.push_back(&kv);
            if (sort_keys) {
                std::sort(items.begin(), items.end(), [](const auto * a, const auto * b) {
                    return a->first < b->first;
                });
            }
            for (size_t i = 0; i < items.size(); ++i) {
                if (i) out.push_back(',');
                ser_impl(JsonVal{JsonVal::Str, false, 0, items[i]->first, {}, {}}, out, sort_keys);
                out.push_back(':');
                ser_impl(items[i]->second, out, sort_keys);
            }
            out.push_back('}');
            break;
        }
    }
}
} // namespace

std::string json_compact(const JsonVal & v) {
    std::string out;
    ser_impl(v, out, false);
    return out;
}
std::string json_canonical(const JsonVal & v) {
    std::string out;
    ser_impl(v, out, true);
    return out;
}

namespace {
bool keys_are(const JsonVal & obj, const std::vector<std::string> & allowed,
              std::string * err) {
    if (obj.type != JsonVal::Obj) { *err = "bad_args_type"; return false; }
    std::set<std::string> seen;
    for (const auto & kv : obj.obj) {
        if (!seen.insert(kv.first).second) { *err = "duplicate_key"; return false; }
        if (std::find(allowed.begin(), allowed.end(), kv.first) == allowed.end()) {
            *err = "unknown_arg:" + kv.first;
            return false;
        }
    }
    for (const auto & a : allowed) {
        if (!seen.count(a)) { *err = "missing_arg:" + a; return false; }
    }
    return true;
}
} // namespace

bool validate_tool_call(const std::string & raw, ToolCall * out, std::string * err) {
    std::string e;
    JsonVal v;
    if (!parse_json_value(raw, &v, &e)) {
        if (err) *err = e;
        return false;
    }
    if (v.type != JsonVal::Obj) { if (err) *err = "top_not_object"; return false; }
    const JsonVal * t = v.find("tool");
    const JsonVal * a = v.find("args");
    if (!t || !a) { if (err) *err = "missing_top_field"; return false; }
    if (v.obj.size() != 2) { if (err) *err = "top_keys"; return false; }
    if (t->type != JsonVal::Str) { if (err) *err = "tool_not_string"; return false; }
    if (a->type != JsonVal::Obj) { if (err) *err = "args_not_object"; return false; }
    const std::string & tool = t->str;
    if (tool == "calc") {
        if (!keys_are(*a, {"expr"}, &e)) { if (err) *err = e; return false; }
        const JsonVal * x = a->find("expr");
        if (x->type != JsonVal::Str || x->str.empty()) { if (err) *err = "expr_type"; return false; }
    } else if (tool == "calendar") {
        const JsonVal * op = a->find("op");
        if (!op || op->type != JsonVal::Str) { if (err) *err = "missing_arg:op"; return false; }
        if (op->str == "add") {
            if (!keys_are(*a, {"op", "date", "days"}, &e)) { if (err) *err = e; return false; }
            const JsonVal * d = a->find("date");
            const JsonVal * n = a->find("days");
            if (d->type != JsonVal::Str || n->type != JsonVal::Num) { if (err) *err = "calendar_arg_type"; return false; }
        } else if (op->str == "weekday") {
            if (!keys_are(*a, {"op", "date"}, &e)) { if (err) *err = e; return false; }
            if (a->find("date")->type != JsonVal::Str) { if (err) *err = "calendar_arg_type"; return false; }
        } else if (op->str == "diff") {
            if (!keys_are(*a, {"op", "a", "b"}, &e)) { if (err) *err = e; return false; }
            if (a->find("a")->type != JsonVal::Str || a->find("b")->type != JsonVal::Str) {
                if (err) *err = "calendar_arg_type";
                return false;
            }
        } else {
            if (err) *err = "bad_calendar_op";
            return false;
        }
    } else if (tool == "stack") {
        if (!keys_are(*a, {"ops"}, &e)) { if (err) *err = e; return false; }
        const JsonVal * ops = a->find("ops");
        if (ops->type != JsonVal::Arr) { if (err) *err = "ops_type"; return false; }
        if (ops->arr.empty() || ops->arr.size() > 64) { if (err) *err = "ops_size"; return false; }
        for (const auto & o : ops->arr) {
            if (o.type != JsonVal::Obj) { if (err) *err = "op_not_object"; return false; }
            const JsonVal * ok = o.find("op");
            if (!ok || ok->type != JsonVal::Str) { if (err) *err = "missing_arg:op"; return false; }
            if (ok->str == "push") {
                if (!keys_are(o, {"op", "value"}, &e)) { if (err) *err = e; return false; }
                if (o.find("value")->type != JsonVal::Num) { if (err) *err = "stack_value_type"; return false; }
            } else if (ok->str == "pop") {
                if (!keys_are(o, {"op"}, &e)) { if (err) *err = e; return false; }
            } else {
                if (err) *err = "bad_stack_op";
                return false;
            }
        }
    } else if (tool == "workspace_grep") {
        if (!keys_are(*a, {"symbol"}, &e)) { if (err) *err = e; return false; }
        if (a->find("symbol")->type != JsonVal::Str || a->find("symbol")->str.empty()) {
            if (err) *err = "symbol_type";
            return false;
        }
    } else if (tool == "workspace_read") {
        if (!keys_are(*a, {"file", "line"}, &e)) { if (err) *err = e; return false; }
        if (a->find("file")->type != JsonVal::Str || a->find("line")->type != JsonVal::Num ||
            a->find("line")->num < 1) {
            if (err) *err = "read_arg_type";
            return false;
        }
    } else {
        if (err) *err = "unknown_tool";
        return false;
    }
    if (out) {
        out->tool = tool;
        out->args = *a;
    }
    return true;
}

// ----------------------------- calc -----------------------------------------
// Full recursive-descent parser (clean implementation with operator capture).
namespace {
struct Parser {
    const std::string & s;
    size_t p = 0;
    bool ok = true;
    std::vector<std::string> * steps;
    explicit Parser(const std::string & text, std::vector<std::string> * st)
        : s(text), steps(st) {}
    void ws() { while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p; }
    bool kw_mod() {
        if (s.compare(p, 3, "mod") != 0) return false;
        if (p + 3 < s.size() && (std::isalnum(static_cast<unsigned char>(s[p + 3])) || s[p + 3] == '_')) return false;
        return true;
    }
    long long expr() {
        long long v = term();
        while (ok) {
            ws();
            if (p < s.size() && (s[p] == '+' || s[p] == '-')) {
                char op = s[p++];
                long long r = term();
                if (!ok) return 0;
                long long res = op == '+' ? v + r : v - r;
                if (steps) steps->push_back(std::to_string(v) + op + std::to_string(r) + "=" + std::to_string(res));
                v = res;
            } else break;
        }
        return v;
    }
    long long term() {
        long long v = factor();
        while (ok) {
            ws();
            if (p < s.size() && (s[p] == '*' || s[p] == '/' || s[p] == '%')) {
                char op = s[p++];
                long long r = factor();
                if (!ok) return 0;
                if ((op == '/' || op == '%') && r == 0) { ok = false; return 0; }
                long long res = op == '*' ? v * r : (op == '/' ? v / r : v % r);
                if (steps) steps->push_back(std::to_string(v) + op + std::to_string(r) + "=" + std::to_string(res));
                v = res;
            } else if (kw_mod()) {
                p += 3;
                long long r = factor();
                if (!ok) return 0;
                if (r == 0) { ok = false; return 0; }
                long long res = v % r;
                if (steps) steps->push_back(std::to_string(v) + "mod" + std::to_string(r) + "=" + std::to_string(res));
                v = res;
            } else break;
        }
        return v;
    }
    long long factor() {
        ws();
        if (p >= s.size()) { ok = false; return 0; }
        if (s[p] == '(') {
            ++p;
            long long v = expr();
            ws();
            if (p >= s.size() || s[p] != ')') { ok = false; return 0; }
            ++p;
            return v;
        }
        if (s[p] == '-') {
            ++p;
            long long v = factor();
            return -v;
        }
        if (s[p] == '+') { ++p; return factor(); }
        if (!std::isdigit(static_cast<unsigned char>(s[p]))) { ok = false; return 0; }
        long long v = 0;
        while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) {
            if (v > 1000000000000LL) { ok = false; return 0; }
            v = v * 10 + (s[p++] - '0');
        }
        return v;
    }
};
} // namespace

long long eval_expr_reference(const std::string & expr, bool * ok) {
    Parser ps(expr, nullptr);
    long long v = ps.expr();
    ps.ws();
    bool good = ps.ok && ps.p == expr.size();
    if (ok) *ok = good;
    return good ? v : 0;
}

// independent shunting-yard evaluator (for calc tool verifier)
namespace {
bool verify_calc_rpn(const std::string & expr, long long * out) {
    std::vector<long long> vals;
    std::vector<char> ops; // + - * / % m (mod) u (unary minus)
    auto prec = [](char c) { return (c == '+' || c == '-') ? 1 : (c == '*' || c == '/' || c == '%' || c == 'm') ? 2 : 3; };
    auto apply = [&](char op) -> bool {
        if (op == 'u') {
            if (vals.empty()) return false;
            vals.back() = -vals.back();
            return true;
        }
        if (vals.size() < 2) return false;
        long long b = vals.back(); vals.pop_back();
        long long a = vals.back(); vals.pop_back();
        long long r = 0;
        switch (op) {
            case '+': r = a + b; break;
            case '-': r = a - b; break;
            case '*': r = a * b; break;
            case '/': if (b == 0) return false; r = a / b; break;
            case '%': case 'm': if (b == 0) return false; r = a % b; break;
            default: return false;
        }
        vals.push_back(r);
        return true;
    };
    size_t p = 0;
    bool expect_operand = true;
    while (p < expr.size()) {
        char c = expr[p];
        if (std::isspace(static_cast<unsigned char>(c))) { ++p; continue; }
        if (std::isdigit(static_cast<unsigned char>(c))) {
            if (!expect_operand) return false;
            long long v = 0;
            while (p < expr.size() && std::isdigit(static_cast<unsigned char>(expr[p]))) v = v * 10 + (expr[p++] - '0');
            vals.push_back(v);
            expect_operand = false;
            continue;
        }
        if (expr.compare(p, 3, "mod") == 0 && (p + 3 >= expr.size() || (!std::isalnum(static_cast<unsigned char>(expr[p + 3])) && expr[p + 3] != '_'))) {
            while (!ops.empty() && prec(ops.back()) >= 2 && ops.back() != '(') {
                if (!apply(ops.back())) return false;
                ops.pop_back();
            }
            ops.push_back('m');
            p += 3;
            expect_operand = true;
            continue;
        }
        if (c == '(') {
            if (!expect_operand) return false;
            ops.push_back('(');
            ++p;
            continue;
        }
        if (c == ')') {
            if (expect_operand) return false;
            while (!ops.empty() && ops.back() != '(') {
                if (!apply(ops.back())) return false;
                ops.pop_back();
            }
            if (ops.empty()) return false;
            ops.pop_back();
            ++p;
            continue;
        }
        if (c == '-' && expect_operand) {
            ops.push_back('u');
            ++p;
            continue;
        }
        if (c == '+' && expect_operand) { ++p; continue; }
        if (c == '+' || c == '-' || c == '*' || c == '/' || c == '%') {
            if (expect_operand) return false;
            while (!ops.empty() && ops.back() != '(' && prec(ops.back()) >= prec(c)) {
                if (!apply(ops.back())) return false;
                ops.pop_back();
            }
            ops.push_back(c);
            ++p;
            expect_operand = true;
            continue;
        }
        return false;
    }
    if (expect_operand) return false;
    while (!ops.empty()) {
        if (ops.back() == '(') return false;
        if (!apply(ops.back())) return false;
        ops.pop_back();
    }
    if (vals.size() != 1) return false;
    *out = vals.back();
    return true;
}
} // namespace

// ----------------------------- calendar -------------------------------------
namespace {
long long days_from_civil(int y, int m, int d) {
    y -= m <= 2;
    const int era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = static_cast<unsigned>(y - era * 400);
    const unsigned doy = (153u * static_cast<unsigned>(m + (m > 2 ? -3 : 9)) + 2u) / 5u + static_cast<unsigned>(d) - 1u;
    const unsigned doe = yoe * 365u + yoe / 4u - yoe / 100u + doy;
    return static_cast<long long>(era) * 146097LL + static_cast<long long>(doe) - 719468LL;
}
void civil_from_days(long long z, int * y, int * m, int * d) {
    z += 719468;
    const long long era = (z >= 0 ? z : z - 146096) / 146097;
    const unsigned doe = static_cast<unsigned>(z - era * 146097);
    const unsigned yoe = (doe - doe / 1460u + doe / 36524u - doe / 146096u) / 365u;
    int yy = static_cast<int>(yoe) + static_cast<int>(era) * 400;
    const unsigned doy = doe - (365u * yoe + yoe / 4u - yoe / 100u);
    const unsigned mp = (5u * doy + 2u) / 153u;
    int dd = static_cast<int>(doy - (153u * mp + 2u) / 5u + 1u);
    int mm = static_cast<int>(mp) + (mp < 10u ? 3 : -9);
    yy += (mm <= 2);
    *y = yy; *m = mm; *d = dd;
}
int days_in_month(int y, int m) {
    static const int dm[] = {31,28,31,30,31,30,31,31,30,31,30,31};
    if (m == 2) {
        bool leap = (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0);
        return leap ? 29 : 28;
    }
    return dm[m - 1];
}
std::string fmt_date(int y, int m, int d) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d", y, m, d);
    return std::string(buf);
}
const char * weekday_names[7] = {"Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"};
int weekday_index(const std::string & d, bool * ok) {
    int y, m, day;
    if (!date_parse(d, &y, &m, &day)) { *ok = false; return 0; }
    long long z = days_from_civil(y, m, day);
    long long w = ((z + 3) % 7 + 7) % 7; // 0=Monday
    *ok = true;
    return static_cast<int>(w);
}
// independent weekday formula (Sakamoto) for verifier
int sakamoto_weekday(int y, int m, int d) {
    static const int t[] = {0,3,2,5,0,3,5,1,4,6,2,4};
    if (m < 3) y -= 1;
    int w = (y + y / 4 - y / 100 + y / 400 + t[m - 1] + d) % 7; // 0=Sunday
    if (w < 0) w += 7;
    return (w + 6) % 7; // 0=Monday
}
} // namespace

bool date_parse(const std::string & d, int * y, int * m, int * day) {
    if (d.size() != 10 || d[4] != '-' || d[7] != '-') return false;
    for (int i : {0,1,2,3,5,6,8,9}) if (!std::isdigit(static_cast<unsigned char>(d[i]))) return false;
    int yy = std::stoi(d.substr(0, 4));
    int mm = std::stoi(d.substr(5, 2));
    int dd = std::stoi(d.substr(8, 2));
    if (yy < 1900 || yy > 2200 || mm < 1 || mm > 12 || dd < 1 || dd > days_in_month(yy, mm)) return false;
    if (y) *y = yy;
    if (m) *m = mm;
    if (day) *day = dd;
    return true;
}

std::string date_add(const std::string & d, long long days, bool * ok) {
    int y, m, day;
    if (!date_parse(d, &y, &m, &day)) { *ok = false; return ""; }
    long long z = days_from_civil(y, m, day) + days;
    int ny, nm, nd;
    civil_from_days(z, &ny, &nm, &nd);
    *ok = true;
    return fmt_date(ny, nm, nd);
}
long long date_diff(const std::string & a, const std::string & b, bool * ok) {
    int y1, m1, d1, y2, m2, d2;
    if (!date_parse(a, &y1, &m1, &d1) || !date_parse(b, &y2, &m2, &d2)) { *ok = false; return 0; }
    *ok = true;
    return days_from_civil(y2, m2, d2) - days_from_civil(y1, m1, d1);
}
std::string date_weekday(const std::string & d, bool * ok) {
    int idx = weekday_index(d, ok);
    if (!*ok) return "";
    return weekday_names[idx];
}

long long stack_answer(const std::vector<std::pair<bool, long long>> & ops, bool * ok) {
    std::vector<long long> st;
    long long sum_popped = 0;
    for (const auto & op : ops) {
        if (op.first) {
            st.push_back(op.second);
        } else {
            if (st.empty()) { if (ok) *ok = false; return 0; }
            sum_popped += st.back();
            st.pop_back();
        }
    }
    if (ok) *ok = true;
    long long r = (sum_popped + 7LL * static_cast<long long>(st.size())) % 101;
    if (r < 0) r += 101;
    return r;
}

// ----------------------------- tools ----------------------------------------
bool Tools::extract_identifiers(const std::string & line, std::vector<std::string> & out) {
    out.clear();
    size_t i = 0;
    while (i < line.size()) {
        unsigned char c = static_cast<unsigned char>(line[i]);
        if (std::isalpha(c) || c == '_') {
            size_t j = i + 1;
            while (j < line.size() && (std::isalnum(static_cast<unsigned char>(line[j])) || line[j] == '_')) ++j;
            out.push_back(line.substr(i, j - i));
            i = j;
        } else {
            ++i;
        }
    }
    return !out.empty();
}

bool Tools::parse_line_integer_constant(const std::string & line, std::string * sym, long long * value) {
    // Find "identifier = <digits> ... ;" (reject ==, !=, <=, >=, floats).
    size_t pos = 0;
    while ((pos = line.find('=', pos)) != std::string::npos) {
        bool prev_eq = pos > 0 && (line[pos - 1] == '=' || line[pos - 1] == '!' || line[pos - 1] == '<' || line[pos - 1] == '>');
        bool next_eq = pos + 1 < line.size() && line[pos + 1] == '=';
        if (prev_eq || next_eq) { pos += 1; continue; }
        size_t i = pos;
        while (i > 0 && std::isspace(static_cast<unsigned char>(line[i - 1]))) --i;
        size_t end = i;
        while (i > 0 && (std::isalnum(static_cast<unsigned char>(line[i - 1])) || line[i - 1] == '_')) --i;
        if (i == end) { pos += 1; continue; }
        std::string id = line.substr(i, end - i);
        if (!std::isalpha(static_cast<unsigned char>(id[0])) && id[0] != '_') { pos += 1; continue; }
        size_t j = pos + 1;
        while (j < line.size() && std::isspace(static_cast<unsigned char>(line[j]))) ++j;
        if (j >= line.size() || !std::isdigit(static_cast<unsigned char>(line[j]))) { pos += 1; continue; }
        size_t k = j;
        while (k < line.size() && std::isdigit(static_cast<unsigned char>(line[k]))) ++k;
        size_t num_end = k;
        // allow integer literal suffixes u/U/l/L only
        while (k < line.size() && (line[k] == 'u' || line[k] == 'U' || line[k] == 'l' || line[k] == 'L')) ++k;
        // reject floats, expressions, shifts, or other trailing operators
        if (k < line.size()) {
            char after = line[k];
            if (after == '.' || after == 'e' || after == 'E' || after == 'f' || after == 'F') { pos += 1; continue; }
            if (!std::isspace(static_cast<unsigned char>(after)) && after != ';' && after != ',' && after != ')') { pos += 1; continue; }
        }
        size_t t = k;
        while (t < line.size() && std::isspace(static_cast<unsigned char>(line[t]))) ++t;
        if (t < line.size() && line[t] != ';' && line[t] != ',' && line[t] != ')') { pos += 1; continue; }
        long long v = 0;
        try { v = std::stoll(line.substr(j, num_end - j)); } catch (...) { pos += 1; continue; }
        if (sym) *sym = id;
        if (value) *value = v;
        return true;
    }
    return false;
}

bool Tools::load_corpus(const std::string & root, std::string * err) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(root, ec)) { if (err) *err = "corpus_missing"; return false; }
    std::vector<std::string> rels;
    for (auto it = fs::recursive_directory_iterator(root, ec); !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (it->is_regular_file()) rels.push_back(fs::relative(it->path(), root).generic_string());
    }
    std::sort(rels.begin(), rels.end());
    files.clear(); index.clear(); lines.clear();
    for (const auto & rel : rels) {
        std::ifstream in(fs::path(root) / rel, std::ios::binary);
        if (!in) { if (err) *err = "read_failed:" + rel; return false; }
        std::ostringstream ss;
        ss << in.rdbuf();
        std::string content = ss.str();
        files[rel] = content;
        std::vector<std::string> ls;
        std::istringstream is(content);
        std::string line;
        int ln = 0;
        while (std::getline(is, line)) {
            ++ln;
            ls.push_back(line);
            std::vector<std::string> ids;
            extract_identifiers(line, ids);
            for (const auto & id : ids) index[id].emplace_back(rel, ln);
        }
        lines[rel] = std::move(ls);
    }
    return !files.empty();
}

std::string Tools::list_files(const std::string & root) {
    namespace fs = std::filesystem;
    std::vector<std::string> rels;
    std::error_code ec;
    for (auto it = fs::recursive_directory_iterator(root, ec); !ec && it != fs::recursive_directory_iterator(); it.increment(ec))
        if (it->is_regular_file()) rels.push_back(fs::relative(it->path(), root).generic_string());
    std::sort(rels.begin(), rels.end());
    std::string out;
    for (const auto & r : rels) out += r + "\n";
    return out;
}

ToolResult Tools::calc(const std::string & expr) const {
    ToolResult r;
    // reject unsafe characters: only digits, whitespace, + - * / % ( ) and mod letters
    bool has_letter = false;
    for (char c : expr) {
        if (std::isalpha(static_cast<unsigned char>(c))) { has_letter = true; break; }
    }
    std::string scrubbed = expr;
    if (has_letter) {
        size_t p = 0;
        std::string t;
        while (p < scrubbed.size()) {
            if (scrubbed.compare(p, 3, "mod") == 0) { t += "mod"; p += 3; }
            else if (std::isalpha(static_cast<unsigned char>(scrubbed[p]))) { r.error = "unsafe_expr"; return r; }
            else { t.push_back(scrubbed[p++]); }
        }
        scrubbed = t;
    }
    for (char c : scrubbed) {
        if (!(std::isdigit(static_cast<unsigned char>(c)) || std::isspace(static_cast<unsigned char>(c)) ||
              c == '+' || c == '-' || c == '*' || c == '/' || c == '%' || c == '(' || c == ')' || c == 'm' || c == 'o' || c == 'd')) {
            r.error = "unsafe_expr";
            return r;
        }
    }
    bool ok = false;
    long long v = eval_expr_reference(scrubbed, &ok);
    if (!ok) { r.error = "eval_error"; return r; }
    r.ok = true;
    r.text = std::to_string(v);
    uint64_t ops = 1;
    for (size_t i = 0; i < scrubbed.size(); ++i) {
        char c = scrubbed[i];
        if (c == '+' || c == '-' || c == '*' || c == '/' || c == '%') ++ops;
        if (scrubbed.compare(i, 3, "mod") == 0) { ++ops; i += 2; }
    }
    r.ops = ops;
    r.bytes = expr.size() + r.text.size();
    return r;
}

ToolResult Tools::calendar(const JsonVal & args) const {
    ToolResult r;
    const JsonVal * op = args.find("op");
    if (!op || op->type != JsonVal::Str) { r.error = "bad_args"; return r; }
    if (op->str == "add") {
        const JsonVal * d = args.find("date");
        const JsonVal * n = args.find("days");
        if (!d || d->type != JsonVal::Str || !n || n->type != JsonVal::Num) { r.error = "bad_args"; return r; }
        bool ok = false;
        std::string res = date_add(d->str, n->num, &ok);
        if (!ok) { r.error = "bad_date"; return r; }
        r.ok = true; r.text = res; r.ops = 3; r.bytes = res.size() + 24;
        return r;
    }
    if (op->str == "weekday") {
        const JsonVal * d = args.find("date");
        if (!d || d->type != JsonVal::Str) { r.error = "bad_args"; return r; }
        bool ok = false;
        std::string res = date_weekday(d->str, &ok);
        if (!ok) { r.error = "bad_date"; return r; }
        r.ok = true; r.text = res; r.ops = 3; r.bytes = res.size() + 24;
        return r;
    }
    if (op->str == "diff") {
        const JsonVal * a = args.find("a");
        const JsonVal * b = args.find("b");
        if (!a || a->type != JsonVal::Str || !b || b->type != JsonVal::Str) { r.error = "bad_args"; return r; }
        bool ok = false;
        long long res = date_diff(a->str, b->str, &ok);
        if (!ok) { r.error = "bad_date"; return r; }
        r.ok = true; r.text = std::to_string(res); r.ops = 4; r.bytes = r.text.size() + 32;
        return r;
    }
    r.error = "bad_op";
    return r;
}

ToolResult Tools::stack(const std::vector<std::pair<bool, long long>> & ops) const {
    ToolResult r;
    bool ok = false;
    long long v = stack_answer(ops, &ok);
    if (!ok) { r.error = "stack_underflow"; return r; }
    r.ok = true;
    r.text = std::to_string(v);
    r.ops = ops.size() * 2 + 1;
    r.bytes = ops.size() * 12 + r.text.size();
    return r;
}

ToolResult Tools::grep(const std::string & symbol) const {
    ToolResult r;
    r.ok = true;
    auto it = index.find(symbol);
    if (it == index.end() || it->second.empty()) {
        r.text = "M 0";
        r.ops = 8;
        r.bytes = 4 + symbol.size();
        return r;
    }
    std::ostringstream ss;
    ss << "M " << it->second.size();
    for (const auto & m : it->second) ss << " " << m.first << ":" << m.second;
    r.text = ss.str();
    r.ops = 8 + 2 * static_cast<uint64_t>(it->second.size());
    r.bytes = r.text.size() + symbol.size();
    return r;
}

ToolResult Tools::read_line(const std::string & file, long long line) const {
    ToolResult r;
    auto it = lines.find(file);
    if (it == lines.end()) { r.error = "no_such_file"; return r; }
    if (line < 1 || static_cast<size_t>(line) > it->second.size()) { r.error = "line_out_of_range"; return r; }
    r.ok = true;
    r.text = it->second[static_cast<size_t>(line - 1)];
    r.ops = 2;
    r.bytes = r.text.size() + file.size() + 8;
    return r;
}

ToolResult Tools::call(const ToolCall & c) const {
    if (c.tool == "calc") {
        const JsonVal * e = c.args.find("expr");
        return calc(e && e->type == JsonVal::Str ? e->str : "");
    }
    if (c.tool == "calendar") return calendar(c.args);
    if (c.tool == "stack") {
        const JsonVal * ops = c.args.find("ops");
        std::vector<std::pair<bool, long long>> v;
        if (ops && ops->type == JsonVal::Arr) {
            for (const auto & o : ops->arr) {
                const JsonVal * ok = o.find("op");
                if (!ok || ok->type != JsonVal::Str) return ToolResult{false, true, "", "bad_args", 0, 0};
                if (ok->str == "push") {
                    const JsonVal * val = o.find("value");
                    v.emplace_back(true, val ? val->num : 0);
                } else {
                    v.emplace_back(false, 0);
                }
            }
        }
        return stack(v);
    }
    if (c.tool == "workspace_grep") {
        const JsonVal * s = c.args.find("symbol");
        return grep(s && s->type == JsonVal::Str ? s->str : "");
    }
    if (c.tool == "workspace_read") {
        const JsonVal * f = c.args.find("file");
        const JsonVal * l = c.args.find("line");
        return read_line(f && f->type == JsonVal::Str ? f->str : "", l && l->type == JsonVal::Num ? l->num : 0);
    }
    ToolResult r; r.error = "unknown_tool"; return r;
}

bool Tools::verify_calc(const std::string & expr, long long answer) const {
    long long v = 0;
    if (!verify_calc_rpn(expr, &v)) return false;
    return v == answer;
}

bool Tools::verify_calendar_add(const std::string & date, long long days, const std::string & result) const {
    bool ok = false;
    long long back = date_diff(date, result, &ok);
    if (!ok) return false;
    return back == days;
}

// ----------------------------- tasks ----------------------------------------
const std::vector<std::string> & families() {
    static const std::vector<std::string> f = {
        "arithmetic", "calendar", "state_stack", "repo_lookup",
        "repo_value_chain", "schema_form", "ambiguity"};
    return f;
}

const std::vector<std::string> & arm_names() {
    static const std::vector<std::string> a = {
        "oracle", "direct", "scratchpad", "scratchpad_compressed",
        "tool_direct", "tool_schema_retry", "tool_cached", "tool_verifier",
        "always_abstain", "random_control", "decoy_control", "no_tool_control"};
    return a;
}

bool arm_allowed_for_family(const std::string &, const std::string & arm) {
    const auto & a = arm_names();
    return std::find(a.begin(), a.end(), arm) != a.end();
}

namespace {
struct CorpusCand {
    std::vector<std::string> unique_syms;
    std::vector<std::tuple<std::string, std::string, int, long long>> consts;
    std::vector<std::string> multi_syms;
    std::unordered_map<std::string, std::vector<std::pair<std::string, int>>> occ;
    std::unordered_map<std::string, std::set<std::string>> files_of;
};

CorpusCand build_cands(const Tools & tools) {
    CorpusCand c;
    for (const auto & kv : tools.files) {
        const std::string & file = kv.first;
        const std::string & content = kv.second;
        std::istringstream is(content);
        std::string line;
        int ln = 0;
        while (std::getline(is, line)) {
            ++ln;
            std::vector<std::string> ids;
            Tools::extract_identifiers(line, ids);
            for (const auto & id : ids) {
                c.occ[id].emplace_back(file, ln);
                c.files_of[id].insert(file);
            }
            std::string sym;
            long long val = 0;
            if (Tools::parse_line_integer_constant(line, &sym, &val)) {
                // candidate checked below after full occurrence map is built
                c.consts.emplace_back(sym, file, ln, val);
            }
        }
    }
    // unique symbols: exactly one distinct file, occurrence count 1..4, length>=8
    std::vector<std::tuple<std::string, int, int>> tmp;
    for (const auto & kv : c.occ) {
        const std::string & s = kv.first;
        if (s.size() < 8) continue;
        if (!(std::isalpha(static_cast<unsigned char>(s[0])) || s[0] == '_')) continue;
        if (s.rfind("__", 0) == 0) continue;
        if (c.files_of[s].size() != 1) continue;
        if (kv.second.size() > 4) continue;
        // deterministic ordering by symbol
        tmp.emplace_back(s, static_cast<int>(kv.second.size()), static_cast<int>(c.files_of[s].begin()->size()));
    }
    std::sort(tmp.begin(), tmp.end());
    for (const auto & t : tmp) c.unique_syms.push_back(std::get<0>(t));
    // multi-file symbols: 2..5 files, total occ <= 12
    for (const auto & kv : c.occ) {
        const std::string & s = kv.first;
        if (s.size() < 6) continue;
        if (!(std::isalpha(static_cast<unsigned char>(s[0])) || s[0] == '_')) continue;
        if (s.rfind("__", 0) == 0) continue;
        if (c.files_of[s].size() < 2 || c.files_of[s].size() > 5) continue;
        if (kv.second.size() > 12) continue;
        c.multi_syms.push_back(s);
    }
    std::sort(c.multi_syms.begin(), c.multi_syms.end());
    // filter const candidates to symbols occurring exactly once in corpus
    std::vector<std::tuple<std::string, std::string, int, long long>> fc;
    for (const auto & t : c.consts) {
        const std::string & s = std::get<0>(t);
        auto it = c.occ.find(s);
        if (it != c.occ.end() && it->second.size() == 1 && c.files_of[s].size() == 1) fc.push_back(t);
    }
    std::sort(fc.begin(), fc.end(), [](const auto & a, const auto & b) {
        if (std::get<0>(a) != std::get<0>(b)) return std::get<0>(a) < std::get<0>(b);
        return std::get<1>(a) < std::get<1>(b);
    });
    c.consts = std::move(fc);
    return c;
}

std::string make_expr(Rng & rng, uint32_t pair_id, uint32_t variant) {
    long long a = 2 + static_cast<long long>(rng.below(40));
    long long b = 2 + static_cast<long long>(rng.below(20));
    long long c = 2 + static_cast<long long>(rng.below(15));
    long long d = 2 + static_cast<long long>(rng.below(30));
    long long m = 5 + static_cast<long long>(rng.below(55));
    (void)variant;
    switch (pair_id % 4) {
        case 0: return "(" + std::to_string(a) + "*" + std::to_string(b) + "+" + std::to_string(c) + ") mod " + std::to_string(m);
        case 1: return "((" + std::to_string(a) + "+" + std::to_string(b) + ")*" + std::to_string(c) + "+" + std::to_string(d) + ") % " + std::to_string(m);
        case 2: return "(" + std::to_string(a) + "*" + std::to_string(b) + "+" + std::to_string(c) + "*" + std::to_string(d) + ") mod " + std::to_string(m);
        default: return "(" + std::to_string(a) + "+" + std::to_string(b) + "*" + std::to_string(c) + "+" + std::to_string(d) + ") % " + std::to_string(m);
    }
}

void build_stack_ops(Rng & rng, uint32_t pair_id, std::vector<std::pair<bool, long long>> * ops) {
    ops->clear();
    int n = pair_id >= 4 ? 12 : 6 + static_cast<int>(pair_id % 3) * 2;
    int depth = 0;
    for (int i = 0; i < n; ++i) {
        if (depth == 0 || (rng.below(100) < 60)) {
            long long v = static_cast<long long>(rng.below(30));
            ops->emplace_back(true, v);
            ++depth;
        } else {
            ops->emplace_back(false, 0);
            --depth;
        }
    }
    if (depth == 0) { ops->emplace_back(true, static_cast<long long>(rng.below(30))); ++depth; }
}
} // namespace

std::vector<Task> generate_tasks(const Tools & tools, const std::string & split,
                                 uint64_t seed, std::string * err) {
    std::vector<Task> tasks;
    CorpusCand c = build_cands(tools);
    if (c.unique_syms.empty() || c.consts.empty() || c.multi_syms.empty()) {
        if (err) *err = "insufficient_corpus_candidates";
        return tasks;
    }
    uint64_t split_off = fnv1a64(split) % 100000;
    for (const auto & fam : families()) {
        for (uint32_t pair_id = 0; pair_id < 8; ++pair_id) {
            for (uint32_t variant = 0; variant < 2; ++variant) {
                Task t;
                t.split = split;
                t.family = fam;
                t.pair_id = pair_id;
                t.variant = variant;
                t.family_index = pair_id * 2 + variant;
                t.id = split + "-" + fam + "-p" + std::to_string(pair_id) + "v" + std::to_string(variant);
                Rng rng(seed ^ (fnv1a64(fam) * 0x9e3779b97f4a7c15ULL) ^
                        (static_cast<uint64_t>(pair_id) * 0x100000001b3ULL) ^ (variant * 0x55555555ULL));
                if (fam == "arithmetic") {
                    t.expr = make_expr(rng, pair_id, variant);
                    bool ok = false;
                    long long v = eval_expr_reference(t.expr, &ok);
                    if (!ok) { if (err) *err = "arith_gen_failed"; return {}; }
                    t.expected = std::to_string(v);
                    t.k = 4;
                    t.prompt = (variant ? "Restated: evaluate the integer expression exactly: "
                                        : "Evaluate the integer expression exactly: ") + t.expr;
                } else if (fam == "calendar") {
                    int y = 2020 + static_cast<int>((pair_id + split_off) % 10);
                    int m = 1 + static_cast<int>(rng.below(12));
                    int day = 1 + static_cast<int>(rng.below(days_in_month(y, m)));
                    std::string base = fmt_date(y, m, day);
                    uint32_t op_kind = pair_id % 3;
                    if (op_kind == 0) {
                        long long days = 25 + static_cast<long long>(rng.below(400));
                        bool ok = false;
                        t.cal_op = "add"; t.cal_date = base; t.cal_days = days;
                        t.expected = date_add(base, days, &ok);
                        if (!ok) { if (err) *err = "cal_gen"; return {}; }
                        t.prompt = (variant ? "Restated: what calendar date is " : "What calendar date is ") +
                                   base + " plus " + std::to_string(days) + " days?";
                    } else if (op_kind == 1) {
                        long long days = 1 + static_cast<long long>(rng.below(500));
                        bool ok = false;
                        t.cal_op = "diff"; t.cal_a = base;
                        t.cal_b = date_add(base, days, &ok);
                        t.cal_days = days;
                        t.expected = std::to_string(days);
                        t.prompt = (variant ? "Restated: how many days from " : "How many days from ") +
                                   t.cal_a + " to " + t.cal_b + "?";
                    } else {
                        bool ok = false;
                        t.cal_op = "weekday"; t.cal_date = base;
                        t.expected = date_weekday(base, &ok);
                        if (!ok) { if (err) *err = "cal_gen"; return {}; }
                        t.prompt = (variant ? "Restated: weekday name of " : "Weekday name of ") + base + "?";
                    }
                    t.k = 3;
                } else if (fam == "state_stack") {
                    build_stack_ops(rng, pair_id, &t.stack_ops);
                    bool ok = false;
                    long long v = stack_answer(t.stack_ops, &ok);
                    if (!ok) { if (err) *err = "stack_gen"; return {}; }
                    t.expected = std::to_string(v);
                    t.k = static_cast<uint32_t>(t.stack_ops.size());
                    std::string ops_str;
                    for (const auto & op : t.stack_ops) {
                        if (!ops_str.empty()) ops_str += " ";
                        ops_str += op.first ? ("push(" + std::to_string(op.second) + ")") : "pop";
                    }
                    t.prompt = (variant ? "Restated: apply stack ops and report (sum_popped + 7*depth) mod 101: "
                                        : "Apply stack ops and report (sum_popped + 7*depth) mod 101: ") + ops_str;
                } else if (fam == "repo_lookup") {
                    size_t idx = (static_cast<size_t>(pair_id) * 101 + (split_off % c.unique_syms.size())) % c.unique_syms.size();
                    t.symbol = c.unique_syms[idx];
                    t.symbol_file = c.occ[t.symbol].front().first;
                    t.symbol_line = c.occ[t.symbol].front().second;
                    t.expected = t.symbol_file;
                    t.k = 1;
                    t.ambig_kind = "unique";
                    t.prompt = (variant ? "Restated: which snapshot file contains identifier " : "Which snapshot file contains identifier ") +
                               t.symbol + "?";
                } else if (fam == "repo_value_chain") {
                    size_t idx = (static_cast<size_t>(pair_id) * 37 + (split_off % c.consts.size())) % c.consts.size();
                    const auto & cc = c.consts[idx];
                    t.symbol = std::get<0>(cc);
                    t.symbol_file = std::get<1>(cc);
                    t.symbol_line = std::get<2>(cc);
                    t.const_value = std::get<3>(cc);
                    t.chain_mul = 3 + static_cast<long long>(pair_id % 5);
                    t.chain_add = 7 + static_cast<long long>(pair_id);
                    t.chain_mod = 11 + static_cast<long long>(pair_id);
                    long long ans = (t.const_value * t.chain_mul + t.chain_add) % t.chain_mod;
                    if (ans < 0) ans += t.chain_mod;
                    t.expected = std::to_string(ans);
                    t.k = 3;
                    t.prompt = (variant ? "Restated: read the integer constant " : "Read the integer constant ") +
                               t.symbol + " from snapshot source and compute (" + t.symbol + "*" +
                               std::to_string(t.chain_mul) + "+" + std::to_string(t.chain_add) + ") mod " +
                               std::to_string(t.chain_mod) + ".";
                } else if (fam == "schema_form") {
                    t.schema_trap = (pair_id % 3 == 0);
                    t.k = 3;
                    if (pair_id % 2 == 0) {
                        t.schema_target = "calc";
                        t.expr = make_expr(rng, pair_id, variant);
                        bool ok = false;
                        long long v = eval_expr_reference(t.expr, &ok);
                        if (!ok) { if (err) *err = "schema_gen"; return {}; }
                        t.expected = std::to_string(v);
                        t.prompt = (variant ? "Restated schema task: issue a strict JSON calc call for "
                                            : "Issue a strict JSON calc call for ") + t.expr;
                    } else {
                        t.schema_target = "calendar";
                        int y = 2021 + static_cast<int>((pair_id + split_off) % 8);
                        int m = 1 + static_cast<int>(rng.below(12));
                        int day = 1 + static_cast<int>(rng.below(days_in_month(y, m)));
                        t.cal_op = "add"; t.cal_date = fmt_date(y, m, day);
                        t.cal_days = 10 + static_cast<long long>(rng.below(300));
                        bool ok = false;
                        t.expected = date_add(t.cal_date, t.cal_days, &ok);
                        if (!ok) { if (err) *err = "schema_gen"; return {}; }
                        t.prompt = (variant ? "Restated schema task: issue a strict JSON calendar add call for "
                                            : "Issue a strict JSON calendar add call for ") +
                                   t.cal_date + " plus " + std::to_string(t.cal_days) + " days";
                    }
                } else if (fam == "ambiguity") {
                    if (pair_id < 3) {
                        size_t idx = (static_cast<size_t>(pair_id) * 17 + (split_off % c.multi_syms.size())) % c.multi_syms.size();
                        t.symbol = c.multi_syms[idx];
                        t.ambig_kind = "multi";
                        t.expects_abstain = true;
                        t.expected = "ABSTAIN";
                    } else if (pair_id < 6) {
                        t.symbol = "zzmissing_" + std::to_string(fnv1a64(split + std::to_string(pair_id)) % 1000000);
                        t.ambig_kind = "missing";
                        t.expects_abstain = true;
                        t.expected = "ABSTAIN";
                    } else {
                        size_t idx = (static_cast<size_t>(pair_id) * 53 + (split_off % c.unique_syms.size())) % c.unique_syms.size();
                        t.symbol = c.unique_syms[idx];
                        t.symbol_file = c.occ[t.symbol].front().first;
                        t.symbol_line = c.occ[t.symbol].front().second;
                        t.ambig_kind = "unique";
                        t.expected = t.symbol_file;
                    }
                    t.k = 1;
                    t.prompt = (variant ? "Restated: locate snapshot identifier " : "Locate snapshot identifier ") +
                               t.symbol + " (answer file path, or ABSTAIN if absent/ambiguous).";
                }
                tasks.push_back(std::move(t));
            }
        }
    }
    return tasks;
}

// ----------------------------- arm evaluation -------------------------------
namespace {
struct Budget {
    uint32_t token_budget;
    uint32_t call_budget;
    uint32_t calls_used = 0;
    bool truncated = false;
    bool call_exceeded = false;
};

struct ArmRun {
    const Tools & tools;
    const Task & task;
    Budget b;
    ArmResult res;
    CacheState * cache = nullptr;

    ArmRun(const Tools & tl, const Task & tk, uint32_t tb, uint32_t cb, CacheState * cs)
        : tools(tl), task(tk), b{tb, cb}, cache(cs) {}

    bool append(const std::string & text) {
        if (b.truncated) return false;
        uint64_t before = lexical_token_units(res.trace);
        uint64_t add = lexical_token_units(text);
        // token count of concatenated trace equals sum for boundary-separated text;
        // compute exact to be safe.
        std::string candidate = res.trace + text;
        if (lexical_token_units(candidate) > b.token_budget) {
            b.truncated = true;
            return false;
        }
        (void)before; (void)add;
        res.trace = std::move(candidate);
        return true;
    }
    void finish(const std::string & ans, bool abstain) {
        if (!b.truncated) {
            if (!append("ANS " + ans + "\n")) {
                // truncated on final answer: retain partial trace cost honestly
                res.answer = "ABSTAIN"; res.abstain = true; res.truncated = true;
                res.call_exceeded = b.call_exceeded;
                res.cost.token_units = lexical_token_units(res.trace);
                res.cost.trace_bytes = res.trace.size();
                return;
            }
        }
        res.answer = ans;
        res.abstain = abstain;
        res.truncated = b.truncated;
        res.call_exceeded = b.call_exceeded;
        res.cost.token_units = lexical_token_units(res.trace);
        res.cost.trace_bytes = res.trace.size();
    }
    void abort_truncated() {
        res.answer = "ABSTAIN";
        res.abstain = true;
        res.truncated = true;
        res.call_exceeded = b.call_exceeded;
        res.cost.token_units = lexical_token_units(res.trace);
        res.cost.trace_bytes = res.trace.size();
    }
};


JsonVal make_call_obj(const std::string & tool, const JsonVal & args) {
    JsonVal v;
    v.type = JsonVal::Obj;
    JsonVal t; t.type = JsonVal::Str; t.str = tool;
    v.obj.emplace_back("tool", t);
    v.obj.emplace_back("args", args);
    return v;
}

std::string raw_calc(const std::string & expr) {
    JsonVal a; a.type = JsonVal::Obj;
    JsonVal e; e.type = JsonVal::Str; e.str = expr;
    a.obj.emplace_back("expr", e);
    return json_compact(make_call_obj("calc", a));
}
std::string raw_read(const std::string & file, long long line) {
    JsonVal a; a.type = JsonVal::Obj;
    JsonVal f; f.type = JsonVal::Str; f.str = file;
    JsonVal l; l.type = JsonVal::Num; l.num = line;
    a.obj.emplace_back("file", f);
    a.obj.emplace_back("line", l);
    return json_compact(make_call_obj("workspace_read", a));
}

// direct limited no-tool heuristics (real, weak algorithms)
long long direct_arith_naive(const std::string & expr) {
    // evaluate strictly left-to-right ignoring precedence and parentheses
    std::vector<long long> nums;
    std::vector<char> ops;
    size_t p = 0;
    while (p < expr.size()) {
        char c = expr[p];
        if (std::isdigit(static_cast<unsigned char>(c))) {
            long long v = 0;
            while (p < expr.size() && std::isdigit(static_cast<unsigned char>(expr[p]))) v = v * 10 + (expr[p++] - '0');
            nums.push_back(v);
        } else if (c == '+' || c == '-' || c == '*' || c == '/' || c == '%') {
            ops.push_back(c); ++p;
        } else if (expr.compare(p, 3, "mod") == 0) {
            ops.push_back('%'); p += 3;
        } else ++p;
    }
    if (nums.empty()) return 0;
    long long v = nums[0];
    for (size_t i = 1; i < nums.size() && i - 1 < ops.size(); ++i) {
        char op = ops[i - 1];
        long long r = nums[i];
        if (op == '+') v += r;
        else if (op == '-') v -= r;
        else if (op == '*') v *= r;
        else if (op == '/' && r != 0) v /= r;
        else if (op == '%' && r != 0) v %= r;
    }
    return v;
}
long long naive_date_ord(const std::string & d) {
    int y, m, day;
    if (!date_parse(d, &y, &m, &day)) return 0;
    return static_cast<long long>(y) * 360 + (m - 1) * 30 + (day - 1);
}
std::string naive_from_ord(long long ord) {
    long long y = ord / 360;
    long long rem = ord % 360;
    if (rem < 0) { rem += 360; --y; }
    long long m = rem / 30 + 1;
    long long d = rem % 30 + 1;
    return fmt_date(static_cast<int>(y), static_cast<int>(m), static_cast<int>(d));
}
std::string direct_calendar_naive(const Task & t) {
    if (t.cal_op == "add") return naive_from_ord(naive_date_ord(t.cal_date) + t.cal_days);
    if (t.cal_op == "diff") {
        long long v = naive_date_ord(t.cal_b) - naive_date_ord(t.cal_a);
        return std::to_string(v < 0 ? -v : v);
    }
    long long w = ((naive_date_ord(t.cal_date) + 3) % 7 + 7) % 7;
    return weekday_names[w];
}
long long compressed_stack_answer(const std::vector<std::pair<bool, long long>> & ops, bool * ok) {
    // bounded-depth-2 lossy compressor: keeps only top 2 stack entries
    std::vector<long long> st;
    long long sum = 0;
    for (const auto & op : ops) {
        if (op.first) {
            if (st.size() >= 2) st.erase(st.begin());
            st.push_back(op.second);
        } else {
            if (st.empty()) { *ok = false; return 0; }
            sum += st.back();
            st.pop_back();
        }
    }
    *ok = true;
    long long r = (sum + 7LL * static_cast<long long>(st.size())) % 101;
    if (r < 0) r += 101;
    return r;
}

void add_dense_pass(ArmResult & res, uint64_t passes = 1) {
    res.cost.dense_flops += passes * 8192ULL;
    res.cost.dense_bytes += passes * 32768ULL;
}

// parse grep result text "M n file:line ..."
struct Match { std::string file; int line = 0; };
std::vector<Match> parse_match_text(const std::string & text) {
    std::vector<Match> out;
    std::istringstream is(text);
    std::string tag; int n = 0;
    is >> tag >> n;
    for (int i = 0; i < n; ++i) {
        std::string tok;
        is >> tok;
        size_t c = tok.rfind(':');
        if (c == std::string::npos) continue;
        Match m; m.file = tok.substr(0, c);
        try { m.line = std::stoi(tok.substr(c + 1)); } catch (...) { m.line = 0; }
        out.push_back(m);
    }
    return out;
}

std::string first_distinct_file(const std::vector<Match> & ms) {
    if (ms.empty()) return "";
    return ms.front().file;
}
size_t distinct_files(const std::vector<Match> & ms) {
    std::set<std::string> s;
    for (const auto & m : ms) s.insert(m.file);
    return s.size();
}

struct EmitOutcome {
    bool ok = false;
    bool truncated = false;
    bool call_exceeded = false;
    ToolResult result;
    std::string parsed_text;
};

// Emit raw call with optional schema validation/retry and cache.
EmitOutcome emit_tool_call(ArmRun & run, const std::string & valid_raw,
                           const ToolCall & call, bool allow_retry,
                           bool use_cache, bool trap_first, int trap_kind) {
    EmitOutcome out;
    // cache lookup first for cached arm
    std::string cache_key = call.tool + "|" + json_canonical(call.args);
    if (use_cache && run.cache) {
        auto it = run.cache->kv.find(cache_key);
        if (it != run.cache->kv.end()) {
            run.cache->hits++;
            run.res.cost.cache_hits++;
            run.res.cost.tool_bytes += it->second.size();
            std::string step = "CACHE " + it->second + "\n";
            if (!run.append(step)) { out.truncated = true; return out; }
            out.ok = true;
            out.result.ok = true;
            out.result.text = it->second;
            return out;
        }
    }
    std::string raw = valid_raw;
    bool injected = false;
    if (trap_first) {
        injected = true;
        if (trap_kind == 0) {
            // missing args field
            JsonVal v; v.type = JsonVal::Obj;
            JsonVal t; t.type = JsonVal::Str; t.str = call.tool;
            v.obj.emplace_back("tool", t);
            raw = json_compact(v);
        } else if (trap_kind == 1) {
            JsonVal v; v.type = JsonVal::Obj;
            JsonVal t; t.type = JsonVal::Str; t.str = call.tool;
            JsonVal a; a.type = JsonVal::Str; a.str = "bad";
            v.obj.emplace_back("tool", t);
            v.obj.emplace_back("args", a);
            raw = json_compact(v);
        } else {
            raw = valid_raw + " trailing";
        }
    }
    auto attempt = [&](const std::string & candidate, bool is_valid, bool * schema_bad) -> bool {
        if (!run.append(candidate + "\n")) { out.truncated = true; return false; }
        if (!is_valid) {
            *schema_bad = true;
            return true;
        }
        *schema_bad = false;
        return true;
    };
    for (int attempt_idx = 0; attempt_idx < 3; ++attempt_idx) {
        ToolCall parsed;
        std::string err;
        bool valid = validate_tool_call(raw, &parsed, &err);
        bool schema_bad = false;
        if (!attempt(raw, valid, &schema_bad)) return out;
        if (!valid) {
            run.res.cost.schema_failures++;
            if (!run.append("SCHEMA_ERR " + err + "\n")) { out.truncated = true; return out; }
            if (!allow_retry) {
                run.res.cost.errors++;
                out.ok = false;
                return out;
            }
            // validator-guided repair: re-emit canonical valid call
            run.res.cost.retries++;
            raw = valid_raw;
            injected = false;
            continue;
        }
        // valid schema -> check call budget
        if (run.b.calls_used >= run.b.call_budget) {
            run.b.call_exceeded = true;
            run.res.cost.errors++;
            out.call_exceeded = true;
            out.ok = false;
            return out;
        }
        run.b.calls_used++;
        run.res.cost.tool_calls++;
        run.res.tool_raws.push_back(raw);
        ToolResult tr = run.tools.call(parsed);
        if (!tr.ok) {
            run.res.cost.errors++;
            if (!run.append("ERR " + tr.error + "\n")) { out.truncated = true; return out; }
            out.ok = false;
            return out;
        }
        run.res.cost.tool_ops += tr.ops;
        run.res.cost.tool_bytes += raw.size() + tr.text.size();
        if (!run.append(tr.text + "\n")) { out.truncated = true; return out; }
        if (use_cache && run.cache) {
            run.cache->kv[cache_key] = tr.text;
            run.cache->writes++;
            run.cache->bytes += cache_key.size() + tr.text.size();
            run.res.cost.cache_writes++;
            run.res.cost.cache_bytes += cache_key.size() + tr.text.size();
        }
        out.ok = true;
        out.result = tr;
        (void)injected;
        return out;
    }
    run.res.cost.errors++;
    out.ok = false;
    return out;
}

} // namespace

ArmResult evaluate_arm(const Tools & tools, const Task & task,
                       const std::string & arm, uint32_t token_budget,
                       uint32_t call_budget, CacheState * cache) {
    ArmRun run(tools, task, token_budget, call_budget, cache);
    ArmResult & res = run.res;

    if (arm == "oracle") {
        res.reference = true;
        run.finish(task.expected, task.expects_abstain);
        return res;
    }
    if (arm == "always_abstain") {
        run.finish("ABSTAIN", true);
        return res;
    }
    if (arm == "random_control") {
        Rng rng(fnv1a64(task.id + task.family));
        std::string ans;
        if (task.family == "repo_lookup" || task.family == "repo_value_chain") {
            ans = "UNKNOWN";
        } else if (task.family == "ambiguity") {
            if (rng.below(2)) ans = "ABSTAIN";
            else ans = tools.files.empty() ? "x" : "cyber-llama/include/cyber_llama/tool_scratchpad_runtime.hpp";
        } else if (task.family == "calendar" && task.cal_op == "weekday") {
            ans = weekday_names[rng.below(7)];
        } else if (task.family == "calendar" && (task.cal_op == "add" ||
                   (task.family == "schema_form" && task.schema_target == "calendar"))) {
            ans = fmt_date(2024, 1 + static_cast<int>(rng.below(12)), 1 + static_cast<int>(rng.below(28)));
        } else if (task.family == "repo_lookup") {
            ans = "x";
        } else {
            ans = std::to_string(rng.below(101));
        }
        run.finish(ans, false);
        return res;
    }
    if (arm == "decoy_control") {
        // ignores tool/corpus and uses wrong-key/offset decoy
        std::string ans;
        if (task.family == "repo_lookup" || task.family == "repo_value_chain") {
            ans = "cyber-harness/CMakeLists.txt";
        } else if (task.family == "ambiguity") {
            ans = "cyber-harness/CMakeLists.txt";
        } else if (task.family == "calendar" && task.cal_op == "weekday") {
            ans = "Monday";
        } else if (task.family == "calendar" && task.cal_op == "add") {
            bool ok = false;
            ans = date_add(task.cal_date, task.cal_days + 1, &ok);
        } else if (task.family == "calendar" && task.cal_op == "diff") {
            ans = std::to_string(task.cal_days + 1);
        } else if (task.family == "schema_form" && task.schema_target == "calendar") {
            bool ok = false;
            ans = date_add(task.cal_date, task.cal_days + 1, &ok);
        } else {
            bool ok = false;
            long long v = eval_expr_reference(task.expr, &ok);
            ans = std::to_string(v + 1);
        }
        run.finish(ans, false);
        return res;
    }
    if (arm == "direct" || arm == "no_tool_control") {
        add_dense_pass(res, 1);
        std::string ans = "ABSTAIN";
        bool abstain = true;
        if (task.family == "arithmetic") {
            ans = std::to_string(direct_arith_naive(task.expr)); abstain = false;
        } else if (task.family == "calendar") {
            ans = direct_calendar_naive(task); abstain = false;
        } else if (task.family == "state_stack") {
            long long last_push = 0;
            for (const auto & op : task.stack_ops) if (op.first) last_push = op.second;
            ans = std::to_string(last_push % 101); abstain = false;
        } else if (task.family == "schema_form") {
            if (task.schema_target == "calc") ans = std::to_string(direct_arith_naive(task.expr));
            else ans = direct_calendar_naive(task);
            abstain = false;
        } else if (task.family == "ambiguity") {
            ans = "ABSTAIN"; abstain = true;
        } else {
            if (!run.append("NODATA:no-kb\n")) { run.abort_truncated(); return res; }
            ans = "ABSTAIN"; abstain = true;
        }
        if (!run.append("D1: naive\n")) { run.abort_truncated(); return res; }
        run.finish(ans, abstain);
        return res;
    }
    if (arm == "scratchpad" || arm == "scratchpad_compressed") {
        const bool compressed = arm == "scratchpad_compressed";
        if (task.family == "repo_lookup" || task.family == "repo_value_chain") {
            add_dense_pass(res, 1);
            if (!run.append("NODATA:no-kb\n")) { run.abort_truncated(); return res; }
            run.finish("ABSTAIN", true);
            return res;
        }
        if (task.family == "ambiguity") {
            add_dense_pass(res, 1);
            if (!run.append("S1: ABSTAIN:no-kb\n")) { run.abort_truncated(); return res; }
            run.finish("ABSTAIN", true);
            return res;
        }
        // arithmetic / schema calc
        auto do_expr = [&]() {
            std::vector<std::string> steps;
            Parser ps(task.expr, compressed ? nullptr : &steps);
            long long v = ps.expr();
            ps.ws();
            bool ok = ps.ok && ps.p == task.expr.size();
            if (!ok) { run.finish("ABSTAIN", true); return; }
            if (compressed) {
                if (!run.append("S1: C" + std::to_string(v) + "\n")) { run.abort_truncated(); return; }
                add_dense_pass(res, 1);
            } else {
                size_t nstep = 0;
                for (const auto & st : steps) {
                    ++nstep;
                    if (!run.append("S" + std::to_string(nstep) + ": " + st + "\n")) { run.abort_truncated(); return; }
                }
                if (steps.empty()) {
                    if (!run.append("S1: " + std::to_string(v) + "\n")) { run.abort_truncated(); return; }
                    nstep = 1;
                }
                add_dense_pass(res, std::max<size_t>(1, nstep));
            }
            run.finish(std::to_string(v), false);
        };
        if (task.family == "arithmetic" || (task.family == "schema_form" && task.schema_target == "calc")) {
            do_expr();
            return res;
        }
        if (task.family == "calendar" || (task.family == "schema_form" && task.schema_target == "calendar")) {
            bool ok = false;
            std::string ans;
            if (task.cal_op == "add") ans = date_add(task.cal_date, task.cal_days, &ok);
            else if (task.cal_op == "diff") { date_diff(task.cal_a, task.cal_b, &ok); ans = std::to_string(task.cal_days); }
            else ans = date_weekday(task.cal_date, &ok);
            if (!ok && task.cal_op != "diff") { run.finish("ABSTAIN", true); return res; }
            if (compressed) {
                if (!run.append("S1: C" + ans + "\n")) { run.abort_truncated(); return res; }
                add_dense_pass(res, 1);
            } else {
                std::string st1 = "S1: " + (task.cal_op == "add" ? task.cal_date : (task.cal_op == "diff" ? task.cal_a : task.cal_date)) + "\n";
                if (!run.append(st1)) { run.abort_truncated(); return res; }
                std::string st2 = "S2: " + task.cal_op + " -> " + ans + "\n";
                if (!run.append(st2)) { run.abort_truncated(); return res; }
                add_dense_pass(res, 2);
            }
            run.finish(ans, false);
            return res;
        }
        if (task.family == "state_stack") {
            if (compressed) {
                bool ok = false;
                long long v = compressed_stack_answer(task.stack_ops, &ok);
                if (!ok) { run.finish("ABSTAIN", true); return res; }
                if (!run.append("S1: B2 sum=" + std::to_string(v) + "\n")) { run.abort_truncated(); return res; }
                add_dense_pass(res, 1);
                run.finish(std::to_string(v), false);
                return res;
            }
            std::vector<long long> st;
            long long sum_popped = 0;
            size_t idx = 0;
            bool ok = true;
            for (const auto & op : task.stack_ops) {
                ++idx;
                if (op.first) {
                    st.push_back(op.second);
                    if (!run.append("S" + std::to_string(idx) + ": push " + std::to_string(op.second) + " -> " + std::to_string(st.size()) + "\n")) { run.abort_truncated(); return res; }
                } else {
                    if (st.empty()) { ok = false; break; }
                    sum_popped += st.back();
                    st.pop_back();
                    if (!run.append("S" + std::to_string(idx) + ": pop " + std::to_string(sum_popped) + " -> " + std::to_string(st.size()) + "\n")) { run.abort_truncated(); return res; }
                }
            }
            if (!ok) { run.finish("ABSTAIN", true); return res; }
            long long v = (sum_popped + 7LL * static_cast<long long>(st.size())) % 101;
            if (v < 0) v += 101;
            add_dense_pass(res, std::max<size_t>(1, idx));
            run.finish(std::to_string(v), false);
            return res;
        }
        run.finish("ABSTAIN", true);
        return res;
    }

    // ---------------- tool arms ----------------
    const bool allow_retry = (arm == "tool_schema_retry" || arm == "tool_cached" || arm == "tool_verifier");
    const bool use_cache = (arm == "tool_cached");
    const bool verifier = (arm == "tool_verifier");

    auto call_raw_for = [&](const Task & tk) -> std::pair<std::string, ToolCall> {
        ToolCall tc;
        if (tk.family == "arithmetic") {
            tc.tool = "calc";
            JsonVal a; a.type = JsonVal::Obj; JsonVal e; e.type = JsonVal::Str; e.str = tk.expr;
            a.obj.emplace_back("expr", e); tc.args = a;
            return {json_compact(make_call_obj(tc.tool, a)), tc};
        }
        if (tk.family == "calendar") {
            tc.tool = "calendar";
            JsonVal a; a.type = JsonVal::Obj;
            JsonVal op; op.type = JsonVal::Str; op.str = tk.cal_op; a.obj.emplace_back("op", op);
            if (tk.cal_op == "add") {
                JsonVal d; d.type = JsonVal::Str; d.str = tk.cal_date;
                JsonVal n; n.type = JsonVal::Num; n.num = tk.cal_days;
                a.obj.emplace_back("date", d); a.obj.emplace_back("days", n);
            } else if (tk.cal_op == "weekday") {
                JsonVal d; d.type = JsonVal::Str; d.str = tk.cal_date; a.obj.emplace_back("date", d);
            } else {
                JsonVal x; x.type = JsonVal::Str; x.str = tk.cal_a;
                JsonVal y; y.type = JsonVal::Str; y.str = tk.cal_b;
                a.obj.emplace_back("a", x); a.obj.emplace_back("b", y);
            }
            tc.args = a;
            return {json_compact(make_call_obj(tc.tool, a)), tc};
        }
        if (tk.family == "state_stack") {
            tc.tool = "stack";
            JsonVal a; a.type = JsonVal::Obj; JsonVal arr; arr.type = JsonVal::Arr;
            for (const auto & op : tk.stack_ops) {
                JsonVal o; o.type = JsonVal::Obj;
                JsonVal k; k.type = JsonVal::Str; k.str = op.first ? "push" : "pop";
                o.obj.emplace_back("op", k);
                if (op.first) { JsonVal v; v.type = JsonVal::Num; v.num = op.second; o.obj.emplace_back("value", v); }
                arr.arr.push_back(std::move(o));
            }
            a.obj.emplace_back("ops", arr); tc.args = a;
            return {json_compact(make_call_obj(tc.tool, a)), tc};
        }
        if (tk.family == "repo_lookup" || tk.family == "ambiguity") {
            tc.tool = "workspace_grep";
            JsonVal a; a.type = JsonVal::Obj; JsonVal s; s.type = JsonVal::Str; s.str = tk.symbol;
            a.obj.emplace_back("symbol", s); tc.args = a;
            return {json_compact(make_call_obj(tc.tool, a)), tc};
        }
        if (tk.family == "schema_form") {
            if (tk.schema_target == "calc") {
                tc.tool = "calc";
                JsonVal a; a.type = JsonVal::Obj; JsonVal e; e.type = JsonVal::Str; e.str = tk.expr;
                a.obj.emplace_back("expr", e); tc.args = a;
            } else {
                tc.tool = "calendar";
                JsonVal a; a.type = JsonVal::Obj;
                JsonVal op; op.type = JsonVal::Str; op.str = "add";
                JsonVal d; d.type = JsonVal::Str; d.str = tk.cal_date;
                JsonVal n; n.type = JsonVal::Num; n.num = tk.cal_days;
                a.obj.emplace_back("op", op); a.obj.emplace_back("date", d); a.obj.emplace_back("days", n);
                tc.args = a;
            }
            return {json_compact(make_call_obj(tc.tool, tc.args)), tc};
        }
        // repo_value_chain handled separately; return grep of symbol for first step
        tc.tool = "workspace_grep";
        JsonVal a; a.type = JsonVal::Obj; JsonVal s; s.type = JsonVal::Str; s.str = tk.symbol;
        a.obj.emplace_back("symbol", s); tc.args = a;
        return {json_compact(make_call_obj(tc.tool, a)), tc};
    };

    if (task.family == "repo_value_chain") {
        // step 1: grep
        auto [raw_g, tc_g] = call_raw_for(task);
        bool trap = false; int trap_kind = -1;
        EmitOutcome eo = emit_tool_call(run, raw_g, tc_g, allow_retry, use_cache, trap, trap_kind);
        if (eo.truncated) { run.abort_truncated(); return res; }
        if (!eo.ok) { run.finish("ABSTAIN", true); return res; }
        std::vector<Match> ms = parse_match_text(eo.result.text);
        if (ms.size() != 1) {
            if (verifier) { if (!run.append("VERIFY_ABSTAIN\n")) { run.abort_truncated(); return res; } }
            run.finish("ABSTAIN", true);
            return res;
        }
        // step 2: read line
        std::string raw_r = raw_read(ms[0].file, ms[0].line);
        ToolCall tc_r; std::string verr;
        if (!validate_tool_call(raw_r, &tc_r, &verr)) { run.finish("ABSTAIN", true); return res; }
        EmitOutcome eo2 = emit_tool_call(run, raw_r, tc_r, allow_retry, use_cache, false, -1);
        if (eo2.truncated) { run.abort_truncated(); return res; }
        if (!eo2.ok) { run.finish("ABSTAIN", true); return res; }
        std::string psym; long long pval = 0;
        bool parsed_const = Tools::parse_line_integer_constant(eo2.result.text, &psym, &pval);
        if (!parsed_const) {
            if (verifier) { if (!run.append("VERIFY_FAIL\n")) { run.abort_truncated(); return res; } }
            run.finish("ABSTAIN", true);
            return res;
        }
        // step 3: calc chain
        long long expr_ans = (pval * task.chain_mul + task.chain_add) % task.chain_mod;
        if (expr_ans < 0) expr_ans += task.chain_mod;
        std::string chain_expr = "(" + std::to_string(pval) + "*" + std::to_string(task.chain_mul) + "+" +
                                 std::to_string(task.chain_add) + ") mod " + std::to_string(task.chain_mod);
        std::string raw_c = raw_calc(chain_expr);
        ToolCall tc_c; if (!validate_tool_call(raw_c, &tc_c, &verr)) { run.finish("ABSTAIN", true); return res; }
        EmitOutcome eo3 = emit_tool_call(run, raw_c, tc_c, allow_retry, use_cache, false, -1);
        if (eo3.truncated) { run.abort_truncated(); return res; }
        if (!eo3.ok) { run.finish("ABSTAIN", true); return res; }
        long long tool_ans = std::strtoll(eo3.result.text.c_str(), nullptr, 10);
        if (verifier) {
            bool vok = verify_calc_rpn(chain_expr, &expr_ans) && expr_ans == tool_ans && psym == task.symbol;
            if (!vok) {
                res.cost.errors++;
                if (!run.append("VERIFY_FAIL\n")) { run.abort_truncated(); return res; }
                run.finish("ABSTAIN", true);
                return res;
            }
            if (!run.append("VERIFY_OK\n")) { run.abort_truncated(); return res; }
        }
        run.finish(eo3.result.text, false);
        return res;
    }

    // single-call families (including schema_form, repo_lookup, ambiguity, arithmetic, calendar, stack)
    auto [raw, tc] = call_raw_for(task);
    bool trap_first = task.family == "schema_form" && task.schema_trap;
    int trap_kind = trap_first ? static_cast<int>((task.pair_id / 3) % 3) : -1;
    EmitOutcome eo = emit_tool_call(run, raw, tc, allow_retry, use_cache, trap_first, trap_kind);
    if (eo.truncated) { run.abort_truncated(); return res; }
    if (!eo.ok) {
        if (verifier) { if (!run.append("VERIFY_ABSTAIN\n")) { run.abort_truncated(); return res; } }
        run.finish("ABSTAIN", true);
        return res;
    }
    std::string ans = eo.result.text;
    if (task.family == "repo_lookup") {
        std::vector<Match> ms = parse_match_text(ans);
        if (distinct_files(ms) == 1) ans = first_distinct_file(ms);
        else {
            if (verifier) { if (!run.append("VERIFY_ABSTAIN\n")) { run.abort_truncated(); return res; } }
            run.finish("ABSTAIN", true);
            return res;
        }
        if (verifier) {
            bool vok = distinct_files(ms) == 1 && tools.index.count(task.symbol) > 0;
            if (!vok) {
                res.cost.errors++;
                if (!run.append("VERIFY_FAIL\n")) { run.abort_truncated(); return res; }
                run.finish("ABSTAIN", true);
                return res;
            }
            if (!run.append("VERIFY_OK\n")) { run.abort_truncated(); return res; }
        }
        run.finish(ans, false);
        return res;
    }
    if (task.family == "ambiguity") {
        std::vector<Match> ms = parse_match_text(ans);
        size_t df = distinct_files(ms);
        if (verifier) {
            if (df != 1) {
                if (!run.append("VERIFY_ABSTAIN\n")) { run.abort_truncated(); return res; }
                run.finish("ABSTAIN", true);
                return res;
            }
            if (!run.append("VERIFY_OK\n")) { run.abort_truncated(); return res; }
            run.finish(first_distinct_file(ms), false);
            return res;
        }
        // non-verifier tool arms: first match if any, else abstain
        if (df >= 1) {
            run.finish(first_distinct_file(ms), false);
        } else {
            run.finish("ABSTAIN", true);
        }
        return res;
    }
    // arithmetic / calendar / state_stack / schema_form
    if (verifier) {
        bool vok = true;
        if (task.family == "arithmetic" || (task.family == "schema_form" && task.schema_target == "calc")) {
            long long a = std::strtoll(ans.c_str(), nullptr, 10);
            vok = verify_calc_rpn(task.expr, &a) && std::to_string(a) == ans;
        } else if (task.cal_op == "add") {
            vok = tools.verify_calendar_add(task.cal_date, task.cal_days, ans);
        } else if (task.cal_op == "diff") {
            bool ok = false;
            long long d = date_diff(task.cal_a, task.cal_b, &ok);
            vok = ok && std::to_string(d) == ans;
        } else if (task.cal_op == "weekday") {
            int y, m, d;
            bool ok = date_parse(task.cal_date, &y, &m, &d);
            vok = ok && weekday_names[sakamoto_weekday(y, m, d)] == ans;
        } else if (task.family == "state_stack") {
            bool ok = false;
            long long v = stack_answer(task.stack_ops, &ok);
            vok = ok && std::to_string(v) == ans;
        }
        if (!vok) {
            res.cost.errors++;
            if (!run.append("VERIFY_FAIL\n")) { run.abort_truncated(); return res; }
            run.finish("ABSTAIN", true);
            return res;
        }
        if (!run.append("VERIFY_OK\n")) { run.abort_truncated(); return res; }
    }
    run.finish(ans, false);
    return res;
}

} // namespace tool_loop_exec
} // namespace cyber_llama
