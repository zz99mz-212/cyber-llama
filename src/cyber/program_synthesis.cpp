// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module program_synthesis; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// cyber-llama deterministic bounded symbolic program synthesis (clean-room R176).
// See include/cyber_llama/program_synthesis.hpp for the scope and guarantees.

#include "cyber_llama/program_synthesis.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace program_synthesis {
namespace {

// ---------------------------------------------------------------------------
// SHA-256 (self-contained FIPS 180-4) and canonical JSON helpers
// ---------------------------------------------------------------------------

uint32_t rotr32(uint32_t value, uint32_t shift) noexcept {
    return (value >> shift) | (value << (32u - shift));
}

bool is_hex_sha256(std::string_view value) noexcept {
    if (value.size() != 64u) {
        return false;
    }
    for (char c : value) {
        const bool digit = c >= '0' && c <= '9';
        const bool lower = c >= 'a' && c <= 'f';
        if (!digit && !lower) {
            return false;
        }
    }
    return true;
}

std::string json_escape(std::string_view text) {
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.reserve(text.size() + 2u);
    for (char raw : text) {
        const unsigned char c = static_cast<unsigned char>(raw);
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20u) {
                out += "\\u00";
                out += hex[(c >> 4u) & 0xfu];
                out += hex[c & 0xfu];
            } else {
                out += static_cast<char>(c);
            }
            break;
        }
    }
    return out;
}

std::string hex_u32(uint32_t value) {
    static const char * hex = "0123456789abcdef";
    std::string out(8u, '0');
    for (size_t i = 0u; i < 8u; ++i) {
        out[7u - i] = hex[value & 0xfu];
        value >>= 4u;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Typed values
// ---------------------------------------------------------------------------

Value default_value(Type type) {
    Value value;
    value.type = type;
    return value;
}

std::vector<Value> probe_inputs(Type input_type) {
    std::vector<Value> probes;
    switch (input_type) {
    case Type::Int:
        probes = {make_int(0), make_int(1), make_int(-1), make_int(2), make_int(3)};
        break;
    case Type::Str:
        probes = {make_str(""), make_str("a"), make_str("ab"), make_str("ba"),
                  make_str("abc")};
        break;
    case Type::SeqInt:
        probes = {make_seq_int({}), make_seq_int({1}), make_seq_int({1, 2}),
                  make_seq_int({3, 1, 2}), make_seq_int({2, 2, 0})};
        break;
    case Type::Bool:
        probes = {make_bool(false), make_bool(true)};
        break;
    }
    return probes;
}

std::vector<Value> probe_elements() {
    return {make_int(-1), make_int(0), make_int(1), make_int(2)};
}

// ---------------------------------------------------------------------------
// Typed AST
// ---------------------------------------------------------------------------

enum class Op : uint8_t {
    Input,
    ConstInt,
    ConstStr,
    Elem,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Concat,
    LenStr,
    ReverseStr,
    ReverseSeq,
    SortSeq,
    LenSeq,
    FoldSum,
    FoldMax,
    FoldMin,
    Index,
    Map,
    Filter,
    EqInt,
    LtInt,
};

const char * op_name(Op op) noexcept {
    switch (op) {
    case Op::Input: return "input";
    case Op::ConstInt: return "const_int";
    case Op::ConstStr: return "const_str";
    case Op::Elem: return "elem";
    case Op::Add: return "add";
    case Op::Sub: return "sub";
    case Op::Mul: return "mul";
    case Op::Div: return "div";
    case Op::Mod: return "mod";
    case Op::Concat: return "concat";
    case Op::LenStr: return "len_str";
    case Op::ReverseStr: return "reverse_str";
    case Op::ReverseSeq: return "reverse_seq";
    case Op::SortSeq: return "sort_seq";
    case Op::LenSeq: return "len_seq";
    case Op::FoldSum: return "fold_sum";
    case Op::FoldMax: return "fold_max";
    case Op::FoldMin: return "fold_min";
    case Op::Index: return "index";
    case Op::Map: return "map";
    case Op::Filter: return "filter";
    case Op::EqInt: return "eq_int";
    case Op::LtInt: return "lt_int";
    }
    return "unknown";
}

const char * op_text(Op op) noexcept {
    switch (op) {
    case Op::Input: return "x";
    case Op::ConstInt: return "?";
    case Op::ConstStr: return "?";
    case Op::Elem: return "$";
    case Op::Add: return "add";
    case Op::Sub: return "sub";
    case Op::Mul: return "mul";
    case Op::Div: return "div";
    case Op::Mod: return "mod";
    case Op::Concat: return "concat";
    case Op::LenStr: return "len";
    case Op::ReverseStr: return "rev";
    case Op::ReverseSeq: return "reverse";
    case Op::SortSeq: return "sort";
    case Op::LenSeq: return "length";
    case Op::FoldSum: return "sum";
    case Op::FoldMax: return "max";
    case Op::FoldMin: return "min";
    case Op::Index: return "index";
    case Op::Map: return "map";
    case Op::Filter: return "filter";
    case Op::EqInt: return "eq";
    case Op::LtInt: return "lt";
    }
    return "unknown";
}

struct Expr;
using ExprPtr = std::shared_ptr<Expr>;

struct Expr {
    Op op = Op::Input;
    Type type = Type::Int;
    int64_t ival = 0;
    std::string sval;
    std::vector<ExprPtr> kids;
    uint32_t size = 1u;
    uint32_t depth = 1u;
    std::string text;
};

std::string expr_text(const Expr & expr) {
    switch (expr.op) {
    case Op::Input: return "x";
    case Op::ConstInt: return std::to_string(expr.ival);
    case Op::ConstStr: return "\"" + json_escape(expr.sval) + "\"";
    case Op::Elem: return "$";
    default: break;
    }
    std::string out = op_text(expr.op);
    out += '(';
    for (size_t i = 0u; i < expr.kids.size(); ++i) {
        if (i != 0u) {
            out += ',';
        }
        out += expr.kids[i]->text;
    }
    out += ')';
    return out;
}

ExprPtr make_expr(Op op, Type type, std::vector<ExprPtr> kids,
                  int64_t ival = 0, std::string sval = {}) {
    auto expr = std::make_shared<Expr>();
    expr->op = op;
    expr->type = type;
    expr->ival = ival;
    expr->sval = std::move(sval);
    expr->kids = std::move(kids);
    uint32_t size = 1u;
    uint32_t depth = 1u;
    for (const ExprPtr & kid : expr->kids) {
        size += kid->size;
        depth = std::max(depth, kid->depth + 1u);
    }
    expr->size = size;
    expr->depth = depth;
    expr->text = expr_text(*expr);
    return expr;
}

std::string ast_json(const Expr & expr) {
    std::string out = "{\"op\":\"";
    out += op_name(expr.op);
    out += '"';
    if (expr.op == Op::ConstInt) {
        out += ",\"i\":";
        out += std::to_string(expr.ival);
    } else if (expr.op == Op::ConstStr) {
        out += ",\"s\":\"";
        out += json_escape(expr.sval);
        out += '"';
    }
    if (!expr.kids.empty()) {
        out += ",\"kids\":[";
        for (size_t i = 0u; i < expr.kids.size(); ++i) {
            if (i != 0u) {
                out += ',';
            }
            out += ast_json(*expr.kids[i]);
        }
        out += ']';
    }
    out += '}';
    return out;
}

// ---------------------------------------------------------------------------
// Guarded total evaluation
// ---------------------------------------------------------------------------

struct EvalEnv {
    const Value * input = nullptr;
    const Value * elem = nullptr;
    const Limits * limits = nullptr;
};

struct EvalOut {
    bool ok = false;
    Value value;
    const char * reason = "type";
};

EvalOut eval(const Expr & expr, const EvalEnv & env, uint64_t & steps,
             uint64_t max_steps) {
    if (steps >= max_steps) {
        return {false, Value{}, "budget"};
    }
    ++steps;

    switch (expr.op) {
    case Op::Input:
        if (env.input == nullptr) {
            return {false, Value{}, "unbound"};
        }
        if (env.input->type != expr.type) {
            return {false, Value{}, "type"};
        }
        return {true, *env.input, ""};
    case Op::Elem:
        if (env.elem == nullptr || env.elem->type != Type::Int) {
            return {false, Value{}, "unbound"};
        }
        return {true, *env.elem, ""};
    case Op::ConstInt:
        return {true, make_int(expr.ival), ""};
    case Op::ConstStr:
        return {true, make_str(expr.sval), ""};
    default:
        break;
    }

    if (expr.kids.empty()) {
        return {false, Value{}, "arity"};
    }

    EvalOut lhs = eval(*expr.kids[0], env, steps, max_steps);
    if (!lhs.ok) {
        return lhs;
    }

    if (expr.op == Op::LenStr || expr.op == Op::ReverseStr ||
        expr.op == Op::ReverseSeq || expr.op == Op::SortSeq ||
        expr.op == Op::LenSeq || expr.op == Op::FoldSum ||
        expr.op == Op::FoldMax || expr.op == Op::FoldMin) {
        if (expr.op == Op::LenStr) {
            if (lhs.value.type != Type::Str) {
                return {false, Value{}, "type"};
            }
            return {true, make_int(static_cast<int64_t>(lhs.value.str_value.size())), ""};
        }
        if (expr.op == Op::ReverseStr) {
            if (lhs.value.type != Type::Str) {
                return {false, Value{}, "type"};
            }
            std::string text = lhs.value.str_value;
            std::reverse(text.begin(), text.end());
            return {true, make_str(std::move(text)), ""};
        }
        if (lhs.value.type != Type::SeqInt) {
            return {false, Value{}, "type"};
        }
        if (expr.op == Op::ReverseSeq) {
            std::vector<int64_t> seq = lhs.value.seq_value;
            std::reverse(seq.begin(), seq.end());
            return {true, make_seq_int(std::move(seq)), ""};
        }
        if (expr.op == Op::SortSeq) {
            std::vector<int64_t> seq = lhs.value.seq_value;
            std::sort(seq.begin(), seq.end());
            return {true, make_seq_int(std::move(seq)), ""};
        }
        if (expr.op == Op::LenSeq) {
            return {true, make_int(static_cast<int64_t>(lhs.value.seq_value.size())), ""};
        }
        if (lhs.value.seq_value.empty()) {
            return {false, Value{}, "empty"};
        }
        if (expr.op == Op::FoldSum) {
            int64_t acc = 0;
            for (int64_t item : lhs.value.seq_value) {
                if (__builtin_add_overflow(acc, item, &acc)) {
                    return {false, Value{}, "overflow"};
                }
            }
            return {true, make_int(acc), ""};
        }
        int64_t acc = lhs.value.seq_value[0];
        for (size_t i = 1u; i < lhs.value.seq_value.size(); ++i) {
            const int64_t item = lhs.value.seq_value[i];
            if (expr.op == Op::FoldMax) {
                acc = std::max(acc, item);
            } else {
                acc = std::min(acc, item);
            }
        }
        return {true, make_int(acc), ""};
    }

    // Two-child operators (the lambda child of map/filter is evaluated below).
    if (expr.op == Op::Map || expr.op == Op::Filter) {
        if (lhs.value.type != Type::SeqInt) {
            return {false, Value{}, "type"};
        }
        const uint64_t seq_cap =
            env.limits == nullptr
                ? std::numeric_limits<uint64_t>::max()
                : static_cast<uint64_t>(env.limits->max_value_seq);
        Value out = make_seq_int({});
        for (int64_t item : lhs.value.seq_value) {
            Value elem = make_int(item);
            EvalEnv inner = env;
            inner.elem = &elem;
            EvalOut body = eval(*expr.kids[1], inner, steps, max_steps);
            if (!body.ok) {
                return body;
            }
            if (expr.op == Op::Map) {
                if (body.value.type != Type::Int) {
                    return {false, Value{}, "type"};
                }
                out.seq_value.push_back(body.value.int_value);
            } else {
                if (body.value.type != Type::Bool) {
                    return {false, Value{}, "type"};
                }
                if (body.value.bool_value) {
                    out.seq_value.push_back(item);
                }
            }
            if (static_cast<uint64_t>(out.seq_value.size()) > seq_cap) {
                return {false, Value{}, "seq-limit"};
            }
        }
        return {true, std::move(out), ""};
    }

    EvalOut rhs = eval(*expr.kids[1], env, steps, max_steps);
    if (!rhs.ok) {
        return rhs;
    }

    switch (expr.op) {
    case Op::Add:
    case Op::Sub:
    case Op::Mul:
    case Op::Div:
    case Op::Mod: {
        if (lhs.value.type != Type::Int || rhs.value.type != Type::Int) {
            return {false, Value{}, "type"};
        }
        const int64_t a = lhs.value.int_value;
        const int64_t b = rhs.value.int_value;
        int64_t result = 0;
        if (expr.op == Op::Add) {
            if (__builtin_add_overflow(a, b, &result)) {
                return {false, Value{}, "overflow"};
            }
        } else if (expr.op == Op::Sub) {
            if (__builtin_sub_overflow(a, b, &result)) {
                return {false, Value{}, "overflow"};
            }
        } else if (expr.op == Op::Mul) {
            if (__builtin_mul_overflow(a, b, &result)) {
                return {false, Value{}, "overflow"};
            }
        } else {
            if (b == 0) {
                return {false, Value{}, "div-zero"};
            }
            if (a == std::numeric_limits<int64_t>::min() && b == -1) {
                return {false, Value{}, "overflow"};
            }
            result = expr.op == Op::Div ? a / b : a % b;
        }
        return {true, make_int(result), ""};
    }
    case Op::Concat: {
        if (lhs.value.type != Type::Str || rhs.value.type != Type::Str) {
            return {false, Value{}, "type"};
        }
        const uint64_t cap =
            env.limits == nullptr
                ? std::numeric_limits<uint64_t>::max()
                : static_cast<uint64_t>(env.limits->max_value_str);
        if (static_cast<uint64_t>(lhs.value.str_value.size()) +
                static_cast<uint64_t>(rhs.value.str_value.size()) >
            cap) {
            return {false, Value{}, "str-limit"};
        }
        return {true, make_str(lhs.value.str_value + rhs.value.str_value), ""};
    }
    case Op::Index: {
        if (lhs.value.type != Type::SeqInt || rhs.value.type != Type::Int) {
            return {false, Value{}, "type"};
        }
        const int64_t index = rhs.value.int_value;
        if (index < 0 ||
            static_cast<uint64_t>(index) >= lhs.value.seq_value.size()) {
            return {false, Value{}, "index"};
        }
        return {true, make_int(lhs.value.seq_value[static_cast<size_t>(index)]), ""};
    }
    case Op::EqInt:
    case Op::LtInt: {
        if (lhs.value.type != Type::Int || rhs.value.type != Type::Int) {
            return {false, Value{}, "type"};
        }
        const bool result = expr.op == Op::EqInt
                                ? lhs.value.int_value == rhs.value.int_value
                                : lhs.value.int_value < rhs.value.int_value;
        return {true, make_bool(result), ""};
    }
    default:
        break;
    }
    return {false, Value{}, "op"};
}

// ---------------------------------------------------------------------------
// Typed grammar
// ---------------------------------------------------------------------------

enum : uint32_t {
    kScopeTop = 0u,
    kScopeLambdaInt = 1u,
    kScopeLambdaBool = 2u,
};

struct OpSig {
    Op op;
    Type result;
    std::vector<Type> args;
    bool has_lambda = false;
    Type lambda_result = Type::Int;
};

const std::vector<OpSig> & signatures(uint32_t scope) {
    static const std::vector<OpSig> top = {
        {Op::Add, Type::Int, {Type::Int, Type::Int}, false, Type::Int},
        {Op::Sub, Type::Int, {Type::Int, Type::Int}, false, Type::Int},
        {Op::Mul, Type::Int, {Type::Int, Type::Int}, false, Type::Int},
        {Op::Div, Type::Int, {Type::Int, Type::Int}, false, Type::Int},
        {Op::Mod, Type::Int, {Type::Int, Type::Int}, false, Type::Int},
        {Op::Concat, Type::Str, {Type::Str, Type::Str}, false, Type::Int},
        {Op::LenStr, Type::Int, {Type::Str}, false, Type::Int},
        {Op::ReverseStr, Type::Str, {Type::Str}, false, Type::Int},
        {Op::ReverseSeq, Type::SeqInt, {Type::SeqInt}, false, Type::Int},
        {Op::SortSeq, Type::SeqInt, {Type::SeqInt}, false, Type::Int},
        {Op::LenSeq, Type::Int, {Type::SeqInt}, false, Type::Int},
        {Op::FoldSum, Type::Int, {Type::SeqInt}, false, Type::Int},
        {Op::FoldMax, Type::Int, {Type::SeqInt}, false, Type::Int},
        {Op::FoldMin, Type::Int, {Type::SeqInt}, false, Type::Int},
        {Op::Index, Type::Int, {Type::SeqInt, Type::Int}, false, Type::Int},
        {Op::Map, Type::SeqInt, {Type::SeqInt}, true, Type::Int},
        {Op::Filter, Type::SeqInt, {Type::SeqInt}, true, Type::Bool},
    };
    static const std::vector<OpSig> lambda_int = {
        {Op::Add, Type::Int, {Type::Int, Type::Int}, false, Type::Int},
        {Op::Sub, Type::Int, {Type::Int, Type::Int}, false, Type::Int},
        {Op::Mul, Type::Int, {Type::Int, Type::Int}, false, Type::Int},
        {Op::Div, Type::Int, {Type::Int, Type::Int}, false, Type::Int},
        {Op::Mod, Type::Int, {Type::Int, Type::Int}, false, Type::Int},
    };
    static const std::vector<OpSig> lambda_bool = {
        {Op::EqInt, Type::Bool, {Type::Int, Type::Int}, false, Type::Int},
        {Op::LtInt, Type::Bool, {Type::Int, Type::Int}, false, Type::Int},
    };
    switch (scope) {
    case kScopeLambdaInt: return lambda_int;
    case kScopeLambdaBool: return lambda_bool;
    default: return top;
    }
}

uint32_t child_scope_for(uint32_t scope, Type /*child_type*/) {
    if (scope == kScopeLambdaBool) {
        return kScopeLambdaInt;
    }
    return scope;
}

uint32_t lambda_scope_for(Type lambda_result) {
    return lambda_result == Type::Int ? kScopeLambdaInt : kScopeLambdaBool;
}

uint64_t bucket_key(uint32_t scope, Type type, uint32_t size) {
    return (static_cast<uint64_t>(scope) << 40u) |
           (static_cast<uint64_t>(static_cast<uint32_t>(type)) << 32u) |
           static_cast<uint64_t>(size);
}

// ---------------------------------------------------------------------------
// Size-ordered enumerator with probe equivalence pruning
// ---------------------------------------------------------------------------

class Enumerator {
public:
    Enumerator(const Problem & problem, Type input_type)
        : problem_(problem), limits_(problem.options.limits),
          input_type_(input_type) {}

    const std::vector<ExprPtr> & enumerate(uint32_t scope, Type type,
                                           uint32_t size) {
        const uint64_t key = bucket_key(scope, type, size);
        const auto known = memo_.find(key);
        if (known != memo_.end()) {
            return known->second;
        }

        std::vector<ExprPtr> out;
        if (size == 0u) {
            return memo_.emplace(key, std::move(out)).first->second;
        }

        if (size == 1u) {
            if (scope == kScopeTop && type == input_type_) {
                emit(scope, key, out, make_expr(Op::Input, type, {}));
            }
            if (type == Type::Int) {
                for (int64_t constant : {0, 1, 2}) {
                    emit(scope, key, out,
                         make_expr(Op::ConstInt, type, {}, constant));
                }
            }
            if (type == Type::Str) {
                for (const char * constant : {"", "a", "ab"}) {
                    emit(scope, key, out,
                         make_expr(Op::ConstStr, type, {}, 0, constant));
                }
            }
            if (scope == kScopeLambdaInt && type == Type::Int) {
                emit(scope, key, out, make_expr(Op::Elem, type, {}));
            }
        }

        for (const OpSig & sig : signatures(scope)) {
            if (sig.result != type) {
                continue;
            }
            std::vector<ExprPtr> chosen;
            expand(scope, sig, 0u, size - 1u, chosen, key, out);
        }

        return memo_.emplace(key, std::move(out)).first->second;
    }

    std::string probe_signature_top(const Expr & expr) const {
        return probe_signature(expr, kScopeTop);
    }

    SearchStats snapshot() const {
        SearchStats stats;
        stats.generated = generated_;
        stats.pruned_equivalent = pruned_;
        stats.truncated = truncated_;
        stats.depth_limit_hit = depth_hit_;
        return stats;
    }

    void mark_truncated() { truncated_ = true; }

private:
    void expand(uint32_t scope, const OpSig & sig, size_t index,
                uint32_t remaining, std::vector<ExprPtr> & chosen,
                uint64_t key, std::vector<ExprPtr> & out) {
        const size_t child_count =
            sig.args.size() + (sig.has_lambda ? 1u : 0u);
        if (index == child_count) {
            if (generated_ >= limits_.max_generated) {
                truncated_ = true;
                return;
            }
            ++generated_;
            emit(scope, key, out, make_expr(sig.op, sig.result, chosen));
            return;
        }
        if (generated_ >= limits_.max_generated) {
            truncated_ = true;
            return;
        }
        if (out.size() >= limits_.max_bucket_entries) {
            truncated_ = true;
            return;
        }
        const uint32_t min_rest =
            static_cast<uint32_t>(child_count - index - 1u);
        for (uint32_t size = 1u; size + min_rest <= remaining; ++size) {
            if (index < sig.args.size()) {
                const Type child_type = sig.args[index];
                const uint32_t child_scope =
                    child_scope_for(scope, child_type);
                const std::vector<ExprPtr> & children =
                    enumerate(child_scope, child_type, size);
                for (const ExprPtr & child : children) {
                    chosen.push_back(child);
                    expand(scope, sig, index + 1u, remaining - size, chosen,
                           key, out);
                    chosen.pop_back();
                    if (truncated_ &&
                        out.size() >= limits_.max_bucket_entries) {
                        return;
                    }
                }
            } else {
                if (size > limits_.max_lambda_nodes) {
                    continue;
                }
                const uint32_t lambda_scope =
                    lambda_scope_for(sig.lambda_result);
                const std::vector<ExprPtr> & lambdas =
                    enumerate(lambda_scope, sig.lambda_result, size);
                for (const ExprPtr & lambda : lambdas) {
                    chosen.push_back(lambda);
                    expand(scope, sig, index + 1u, remaining - size, chosen,
                           key, out);
                    chosen.pop_back();
                    if (truncated_ &&
                        out.size() >= limits_.max_bucket_entries) {
                        return;
                    }
                }
            }
        }
    }

    void emit(uint32_t scope, uint64_t key, std::vector<ExprPtr> & out,
              ExprPtr expr) {
        if (expr->depth > limits_.max_depth) {
            depth_hit_ = true;
            return;
        }
        std::set<std::string> & texts = texts_[key];
        if (!texts.insert(expr->text).second) {
            return;
        }
        if (out.size() >= limits_.max_bucket_entries) {
            truncated_ = true;
            return;
        }
        const std::string signature = probe_signature(*expr, scope);
        std::set<std::string> & signatures_seen = signatures_[key];
        if (!signatures_seen.insert(signature).second) {
            ++pruned_;
            return;
        }
        out.push_back(std::move(expr));
    }

    std::string probe_signature(const Expr & expr, uint32_t scope) const {
        std::string out;
        uint64_t steps = 0u;
        const uint64_t probe_steps = 1000000u;
        if (scope == kScopeTop) {
            for (const Value & input : probe_inputs(input_type_)) {
                EvalEnv env{&input, nullptr, &limits_};
                const EvalOut result = eval(expr, env, steps, probe_steps);
                out += result.ok ? value_json(result.value)
                                 : "err:" + std::string(result.reason);
                out += ';';
            }
        } else {
            const Value dummy = default_value(input_type_);
            for (const Value & elem : probe_elements()) {
                EvalEnv env{&dummy, &elem, &limits_};
                const EvalOut result = eval(expr, env, steps, probe_steps);
                out += result.ok ? value_json(result.value)
                                 : "err:" + std::string(result.reason);
                out += ';';
            }
        }
        return out;
    }

    const Problem & problem_;
    Limits limits_;
    Type input_type_;
    std::map<uint64_t, std::vector<ExprPtr>> memo_;
    std::map<uint64_t, std::set<std::string>> texts_;
    std::map<uint64_t, std::set<std::string>> signatures_;
    uint64_t generated_ = 0u;
    uint64_t pruned_ = 0u;
    bool truncated_ = false;
    bool depth_hit_ = false;
};

// ---------------------------------------------------------------------------
// Example checking
// ---------------------------------------------------------------------------

struct ProgramCheck {
    bool pass = false;
    Witness witness;
    bool budget_exhausted = false;
};

ProgramCheck check_program(const Expr & expr,
                           const std::vector<Example> & examples,
                           uint64_t & steps, const Limits & limits) {
    for (const Example & example : examples) {
        EvalEnv env{&example.input, nullptr, &limits};
        const EvalOut result =
            eval(expr, env, steps, limits.max_eval_steps);
        if (!result.ok) {
            Witness witness;
            witness.program_text = expr.text;
            witness.input = example.input;
            witness.expected = example.expected;
            witness.reason = std::string("eval:") + result.reason;
            return {false, std::move(witness),
                    std::string(result.reason) == "budget"};
        }
        if (!(result.value == example.expected)) {
            Witness witness;
            witness.program_text = expr.text;
            witness.input = example.input;
            witness.expected = example.expected;
            witness.actual = result.value;
            witness.reason = "mismatch";
            return {false, std::move(witness), false};
        }
    }
    return {true, Witness{}, false};
}

// ---------------------------------------------------------------------------
// Deterministic random control
// ---------------------------------------------------------------------------

struct Rng {
    uint64_t state = 0u;

    uint64_t next() {
        state += 0x9e3779b97f4a7c15ull;
        uint64_t z = state;
        z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31u);
    }

    uint32_t below(uint32_t bound) {
        if (bound == 0u) {
            return 0u;
        }
        return static_cast<uint32_t>(next() % bound);
    }
};

ExprPtr random_expr(Rng & rng, uint32_t scope, Type type, uint32_t nodes,
                    uint32_t depth, Type input_type, const Limits & limits) {
    std::vector<ExprPtr> leaves;
    if (scope == kScopeTop && type == input_type) {
        leaves.push_back(make_expr(Op::Input, type, {}));
    }
    if (type == Type::Int) {
        for (int64_t constant : {0, 1, 2}) {
            leaves.push_back(
                make_expr(Op::ConstInt, type, {}, constant));
        }
    }
    if (type == Type::Str) {
        for (const char * constant : {"", "a", "ab"}) {
            leaves.push_back(
                make_expr(Op::ConstStr, type, {}, 0, constant));
        }
    }
    if (scope == kScopeLambdaInt && type == Type::Int) {
        leaves.push_back(make_expr(Op::Elem, type, {}));
    }

    std::vector<const OpSig *> ops;
    for (const OpSig & sig : signatures(scope)) {
        if (sig.result == type) {
            ops.push_back(&sig);
        }
    }

    const bool can_expand = nodes > 1u && depth > 1u && !ops.empty();
    if (!can_expand || (!leaves.empty() && rng.below(3u) == 0u)) {
        if (leaves.empty()) {
            return nullptr;
        }
        return leaves[rng.below(static_cast<uint32_t>(leaves.size()))];
    }

    const OpSig & sig = *ops[rng.below(static_cast<uint32_t>(ops.size()))];
    const size_t child_count =
        sig.args.size() + (sig.has_lambda ? 1u : 0u);
    uint32_t remaining = nodes - 1u;
    std::vector<ExprPtr> kids;
    kids.reserve(child_count);
    for (size_t i = 0u; i < child_count; ++i) {
        const uint32_t rest =
            static_cast<uint32_t>(child_count - i - 1u);
        if (remaining <= rest) {
            return nullptr;
        }
        const uint32_t max_child = remaining - rest;
        const uint32_t child_nodes = 1u + rng.below(max_child);
        remaining -= child_nodes;
        ExprPtr child;
        if (i < sig.args.size()) {
            child = random_expr(rng, child_scope_for(scope, sig.args[i]),
                                sig.args[i], child_nodes, depth - 1u,
                                input_type, limits);
        } else {
            const uint32_t lambda_nodes =
                std::min(child_nodes, limits.max_lambda_nodes);
            child = random_expr(rng, lambda_scope_for(sig.lambda_result),
                                sig.lambda_result, lambda_nodes, depth - 1u,
                                input_type, limits);
        }
        if (!child) {
            return nullptr;
        }
        kids.push_back(std::move(child));
    }
    ExprPtr expr = make_expr(sig.op, sig.result, std::move(kids));
    if (expr->size > limits.max_program_nodes ||
        expr->depth > limits.max_depth) {
        return nullptr;
    }
    return expr;
}

// ---------------------------------------------------------------------------
// Certificate helpers
// ---------------------------------------------------------------------------

std::string examples_json(const std::vector<Example> & examples) {
    std::string out = "[";
    for (size_t i = 0u; i < examples.size(); ++i) {
        if (i != 0u) {
            out += ',';
        }
        out += "{\"in\":";
        out += value_json(examples[i].input);
        out += ",\"out\":";
        out += value_json(examples[i].expected);
        out += '}';
    }
    out += ']';
    return out;
}

std::string domain_fingerprint(const std::vector<Example> & train,
                               const std::vector<Example> & heldout) {
    std::string text = "{\"train\":";
    text += examples_json(train);
    text += ",\"heldout\":";
    text += examples_json(heldout);
    text += '}';
    return sha256_hex(text);
}

std::string limits_json(const Limits & limits) {
    std::string out = "{\"max_examples\":";
    out += std::to_string(limits.max_examples);
    out += ",\"max_value_seq\":";
    out += std::to_string(limits.max_value_seq);
    out += ",\"max_value_str\":";
    out += std::to_string(limits.max_value_str);
    out += ",\"max_program_nodes\":";
    out += std::to_string(limits.max_program_nodes);
    out += ",\"max_depth\":";
    out += std::to_string(limits.max_depth);
    out += ",\"max_lambda_nodes\":";
    out += std::to_string(limits.max_lambda_nodes);
    out += ",\"max_bucket_entries\":";
    out += std::to_string(limits.max_bucket_entries);
    out += ",\"max_generated\":";
    out += std::to_string(limits.max_generated);
    out += ",\"max_eval_steps\":";
    out += std::to_string(limits.max_eval_steps);
    out += ",\"max_json_bytes\":";
    out += std::to_string(limits.max_json_bytes);
    out += '}';
    return out;
}

std::string stats_json(const SearchStats & stats) {
    std::string out = "{\"generated\":";
    out += std::to_string(stats.generated);
    out += ",\"pruned_equivalent\":";
    out += std::to_string(stats.pruned_equivalent);
    out += ",\"evaluated\":";
    out += std::to_string(stats.evaluated);
    out += ",\"eval_steps\":";
    out += std::to_string(stats.eval_steps);
    out += ",\"random_trials\":";
    out += std::to_string(stats.random_trials);
    out += ",\"truncated\":";
    out += stats.truncated ? "true" : "false";
    out += ",\"depth_limit_hit\":";
    out += stats.depth_limit_hit ? "true" : "false";
    out += '}';
    return out;
}

std::string refutations_json(const std::vector<Witness> & witnesses) {
    std::string out = "[";
    for (size_t i = 0u; i < witnesses.size(); ++i) {
        if (i != 0u) {
            out += ',';
        }
        out += "{\"program\":\"";
        out += json_escape(witnesses[i].program_text);
        out += "\",\"input\":";
        out += value_json(witnesses[i].input);
        out += ",\"expected\":";
        out += value_json(witnesses[i].expected);
        out += ",\"actual\":";
        out += value_json(witnesses[i].actual);
        out += ",\"reason\":\"";
        out += json_escape(witnesses[i].reason);
        out += "\"}";
    }
    out += ']';
    return out;
}

void set_program(Certificate & certificate, const Expr & expr) {
    certificate.program_text = expr.text;
    certificate.program_size = expr.size;
    certificate.program_depth = expr.depth;
    certificate.program_sha256 = sha256_hex(ast_json(expr));
}

Certificate make_certificate(const Problem & problem, SearchMode mode) {
    Certificate certificate;
    certificate.mode = mode;
    certificate.claim = std::string(kClaim);
    certificate.execution_class = execution_class();
    certificate.limits = problem.options.limits;
    certificate.train_examples = problem.train.size();
    certificate.heldout_examples = problem.heldout.size();
    certificate.domain_sha256 =
        domain_fingerprint(problem.train, problem.heldout);
    return certificate;
}

Certificate sealed(Certificate certificate) {
    seal_certificate(certificate);
    if (certificate.limits.max_json_bytes > 0u &&
        certificate_json(certificate).size() >
            certificate.limits.max_json_bytes) {
        certificate.status = Status::NoDataInvalid;
        certificate.reason = "json-limit";
        certificate.found = false;
        certificate.refutations.clear();
        seal_certificate(certificate);
    }
    return certificate;
}

bool values_within_limits(const std::vector<Example> & examples,
                          const Limits & limits) {
    for (const Example & example : examples) {
        for (const Value * value : {&example.input, &example.expected}) {
            if (value->type == Type::SeqInt &&
                value->seq_value.size() > limits.max_value_seq) {
                return false;
            }
            if (value->type == Type::Str &&
                value->str_value.size() > limits.max_value_str) {
                return false;
            }
        }
    }
    return true;
}

bool same_example_types(const std::vector<Example> & train,
                        const std::vector<Example> & heldout, Type & input_type,
                        Type & output_type) {
    if (train.empty()) {
        return false;
    }
    input_type = train[0].input.type;
    output_type = train[0].expected.type;
    for (const std::vector<Example> * set : {&train, &heldout}) {
        for (const Example & example : *set) {
            if (example.input.type != input_type ||
                example.expected.type != output_type) {
                return false;
            }
        }
    }
    return true;
}

// Enumerative search. Fills the certificate and returns it sealed.
Certificate synthesize_enumerative(const Problem & problem,
                                   Certificate certificate) {
    Enumerator enumerator(problem, certificate.input_type);
    uint64_t steps = 0u;
    std::vector<Witness> refutations;
    std::map<std::string, size_t> behaviour_groups;
    ExprPtr representative;
    bool found_pass = false;

    for (uint32_t size = 1u;
         size <= problem.options.limits.max_program_nodes; ++size) {
        const std::vector<ExprPtr> & bucket =
            enumerator.enumerate(kScopeTop, certificate.output_type, size);
        std::vector<ExprPtr> passing;
        bool stop = false;
        for (const ExprPtr & expr : bucket) {
            ++certificate.stats.evaluated;
            ProgramCheck train =
                check_program(*expr, problem.train, steps,
                              problem.options.limits);
            if (train.budget_exhausted) {
                enumerator.mark_truncated();
                stop = true;
                break;
            }
            if (!train.pass) {
                continue;
            }
            ProgramCheck held =
                check_program(*expr, problem.heldout, steps,
                              problem.options.limits);
            if (held.budget_exhausted) {
                enumerator.mark_truncated();
                stop = true;
                break;
            }
            if (held.pass) {
                passing.push_back(expr);
            } else if (refutations.size() < 4u) {
                refutations.push_back(held.witness);
            }
        }
        if (!passing.empty()) {
            for (const ExprPtr & expr : passing) {
                const std::string signature =
                    enumerator.probe_signature_top(*expr);
                behaviour_groups[signature] += 1u;
                if (!representative) {
                    representative = expr;
                }
            }
            found_pass = true;
            break;
        }
        if (stop) {
            break;
        }
    }

    const SearchStats stats = enumerator.snapshot();
    certificate.stats.generated = stats.generated;
    certificate.stats.pruned_equivalent = stats.pruned_equivalent;
    certificate.stats.eval_steps = steps;
    certificate.stats.truncated = stats.truncated;
    certificate.stats.depth_limit_hit = stats.depth_limit_hit;

    if (found_pass && representative) {
        set_program(certificate, *representative);
        const std::string signature =
            enumerator.probe_signature_top(*representative);
        certificate.equivalent_programs = behaviour_groups[signature];
        certificate.verified_train = problem.train.size();
        certificate.verified_heldout = problem.heldout.size();
        if (behaviour_groups.size() > 1u) {
            certificate.status = Status::NoDataAmbiguous;
            certificate.reason = "ambiguous";
            certificate.found = false;
        } else {
            certificate.status = Status::Ok;
            certificate.reason = "synthesized";
            certificate.found = true;
        }
        return sealed(std::move(certificate));
    }

    certificate.refutations = std::move(refutations);
    if (!certificate.refutations.empty()) {
        certificate.status = Status::RedHoldoutFail;
        certificate.reason = "holdout-fail";
    } else if (stats.truncated) {
        certificate.status = Status::NoDataBudget;
        certificate.reason = "budget";
    } else if (stats.depth_limit_hit) {
        certificate.status = Status::NoDataLimit;
        certificate.reason = "depth-limit";
    } else {
        certificate.status = Status::NoDataNoSolution;
        certificate.reason = "no-solution";
    }
    return sealed(std::move(certificate));
}

Certificate synthesize_random(const Problem & problem,
                              Certificate certificate) {
    Rng rng{problem.options.random_seed};
    uint64_t steps = 0u;
    ExprPtr representative;
    Witness first_refutation;
    bool have_refutation = false;
    bool found = false;

    for (uint64_t trial = 0u; trial < problem.options.random_trials; ++trial) {
        certificate.stats.random_trials = trial + 1u;
        ExprPtr expr = random_expr(
            rng, kScopeTop, certificate.output_type,
            problem.options.limits.max_program_nodes,
            problem.options.limits.max_depth, certificate.input_type,
            problem.options.limits);
        if (!expr) {
            continue;
        }
        ++certificate.stats.evaluated;
        ProgramCheck train = check_program(
            *expr, problem.train, steps, problem.options.limits);
        if (train.budget_exhausted) {
            certificate.stats.truncated = true;
            break;
        }
        if (!train.pass) {
            continue;
        }
        ProgramCheck held = check_program(
            *expr, problem.heldout, steps, problem.options.limits);
        if (held.budget_exhausted) {
            certificate.stats.truncated = true;
            break;
        }
        if (held.pass) {
            representative = expr;
            found = true;
            break;
        }
        if (!have_refutation) {
            first_refutation = held.witness;
            have_refutation = true;
        }
    }

    certificate.stats.eval_steps = steps;
    if (found && representative) {
        set_program(certificate, *representative);
        certificate.equivalent_programs = 1u;
        certificate.verified_train = problem.train.size();
        certificate.verified_heldout = problem.heldout.size();
        certificate.status = Status::Ok;
        certificate.reason = "synthesized";
        certificate.found = true;
    } else if (have_refutation) {
        certificate.refutations.push_back(std::move(first_refutation));
        certificate.status = Status::RedHoldoutFail;
        certificate.reason = "holdout-fail";
    } else {
        certificate.status = Status::NoDataBudget;
        certificate.reason = "random-exhausted";
    }
    return sealed(std::move(certificate));
}

} // namespace

// ---------------------------------------------------------------------------
// Public value / status helpers
// ---------------------------------------------------------------------------

const char * execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * scope_note() noexcept {
    return "synthetic prototype: finite-example-domain certificate only, "
           "classical CPU, no quantum claim";
}

const char * type_name(Type type) noexcept {
    switch (type) {
    case Type::Int: return "int";
    case Type::Str: return "str";
    case Type::Bool: return "bool";
    case Type::SeqInt: return "seq<int>";
    }
    return "unknown";
}

Value make_int(int64_t value) {
    Value out;
    out.type = Type::Int;
    out.int_value = value;
    return out;
}

Value make_bool(bool value) {
    Value out;
    out.type = Type::Bool;
    out.bool_value = value;
    return out;
}

Value make_str(std::string value) {
    Value out;
    out.type = Type::Str;
    out.str_value = std::move(value);
    return out;
}

Value make_seq_int(std::vector<int64_t> value) {
    Value out;
    out.type = Type::SeqInt;
    out.seq_value = std::move(value);
    return out;
}

bool operator==(const Value & a, const Value & b) noexcept {
    if (a.type != b.type) {
        return false;
    }
    switch (a.type) {
    case Type::Int: return a.int_value == b.int_value;
    case Type::Str: return a.str_value == b.str_value;
    case Type::Bool: return a.bool_value == b.bool_value;
    case Type::SeqInt: return a.seq_value == b.seq_value;
    }
    return false;
}

bool operator!=(const Value & a, const Value & b) noexcept {
    return !(a == b);
}

std::string value_json(const Value & value) {
    std::string out = "{\"t\":\"";
    out += type_name(value.type);
    out += "\",\"v\":";
    switch (value.type) {
    case Type::Int: out += std::to_string(value.int_value); break;
    case Type::Str:
        out += '"';
        out += json_escape(value.str_value);
        out += '"';
        break;
    case Type::Bool: out += value.bool_value ? "true" : "false"; break;
    case Type::SeqInt:
        out += '[';
        for (size_t i = 0u; i < value.seq_value.size(); ++i) {
            if (i != 0u) {
                out += ',';
            }
            out += std::to_string(value.seq_value[i]);
        }
        out += ']';
        break;
    }
    out += '}';
    return out;
}

const char * search_mode_name(SearchMode mode) noexcept {
    switch (mode) {
    case SearchMode::Enumerative: return "enumerative";
    case SearchMode::RandomUniform: return "random-uniform";
    }
    return "unknown";
}

const char * status_name(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "ok";
    case Status::NoDataEmpty: return "empty";
    case Status::NoDataInvalid: return "invalid";
    case Status::NoDataInsufficientExamples: return "insufficient-examples";
    case Status::NoDataAmbiguous: return "ambiguous";
    case Status::NoDataBudget: return "budget";
    case Status::NoDataNoSolution: return "no-solution";
    case Status::NoDataLimit: return "limit";
    case Status::RedHoldoutFail: return "holdout-fail";
    case Status::RedTamper: return "tamper";
    case Status::RedEval: return "eval";
    }
    return "unknown";
}

const char * status_token(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "OK";
    case Status::NoDataEmpty: return "NODATA:empty";
    case Status::NoDataInvalid: return "NODATA:invalid";
    case Status::NoDataInsufficientExamples:
        return "NODATA:insufficient-examples";
    case Status::NoDataAmbiguous: return "NODATA:ambiguous";
    case Status::NoDataBudget: return "NODATA:budget";
    case Status::NoDataNoSolution: return "NODATA:no-solution";
    case Status::NoDataLimit: return "NODATA:limit";
    case Status::RedHoldoutFail: return "RED:holdout-fail";
    case Status::RedTamper: return "RED:tamper";
    case Status::RedEval: return "RED:eval";
    }
    return "NODATA:unknown";
}

bool status_is_ok(Status status) noexcept {
    return status == Status::Ok;
}

bool status_is_nodata(Status status) noexcept {
    return static_cast<int32_t>(status) < 0 &&
           static_cast<int32_t>(status) > -10;
}

bool status_is_red(Status status) noexcept {
    return static_cast<int32_t>(status) <= -10;
}

// ---------------------------------------------------------------------------
// Synthesis entry points
// ---------------------------------------------------------------------------

Certificate synthesize(const Problem & problem) {
    Certificate certificate =
        make_certificate(problem, problem.options.mode);
    const Limits & limits = problem.options.limits;

    if (problem.train.empty()) {
        certificate.status = Status::NoDataEmpty;
        certificate.reason = "empty-train";
        return sealed(std::move(certificate));
    }
    if (problem.options.min_train_examples == 0u ||
        limits.max_program_nodes == 0u || limits.max_depth == 0u ||
        limits.max_bucket_entries == 0u || limits.max_generated == 0u ||
        limits.max_eval_steps == 0u) {
        certificate.status = Status::NoDataInvalid;
        certificate.reason = "limits";
        return sealed(std::move(certificate));
    }
    if (problem.train.size() > limits.max_examples ||
        problem.heldout.size() > limits.max_examples) {
        certificate.status = Status::NoDataInvalid;
        certificate.reason = "examples-limit";
        return sealed(std::move(certificate));
    }
    if (problem.train.size() < problem.options.min_train_examples ||
        problem.heldout.size() < problem.options.min_heldout_examples) {
        certificate.status = Status::NoDataInsufficientExamples;
        certificate.reason = "insufficient-examples";
        return sealed(std::move(certificate));
    }
    Type input_type = Type::Int;
    Type output_type = Type::Int;
    if (!same_example_types(problem.train, problem.heldout, input_type,
                            output_type)) {
        certificate.status = Status::NoDataInvalid;
        certificate.reason = "example-types";
        return sealed(std::move(certificate));
    }
    certificate.types_known = true;
    certificate.input_type = input_type;
    certificate.output_type = output_type;
    if (!values_within_limits(problem.train, limits) ||
        !values_within_limits(problem.heldout, limits)) {
        certificate.status = Status::NoDataInvalid;
        certificate.reason = "value-limit";
        return sealed(std::move(certificate));
    }

    if (problem.options.mode == SearchMode::RandomUniform) {
        return synthesize_random(problem, std::move(certificate));
    }
    return synthesize_enumerative(problem, std::move(certificate));
}

Certificate synthesize(const std::vector<Example> & train,
                        const std::vector<Example> & heldout,
                        const Options & options) {
    Problem problem;
    problem.train = train;
    problem.heldout = heldout;
    problem.options = options;
    return synthesize(problem);
}

Certificate run_control(const Problem & problem, SearchMode mode,
                        uint64_t seed) {
    Problem copy = problem;
    copy.options.mode = mode;
    copy.options.random_seed = seed;
    return synthesize(copy);
}

// ---------------------------------------------------------------------------
// Canonical JSON / receipt
// ---------------------------------------------------------------------------

std::string certificate_preimage(const Certificate & certificate) {
    std::string out;
    out.reserve(1024u);
    out += "{\"schema\":\"";
    out += std::string(kSchemaId);
    out += "\",\"schema_version\":";
    out += std::to_string(certificate.schema_version);
    out += ",\"status\":\"";
    out += status_name(certificate.status);
    out += "\",\"status_token\":\"";
    out += status_token(certificate.status);
    out += "\",\"reason\":\"";
    out += json_escape(certificate.reason);
    out += "\",\"claim\":\"";
    out += json_escape(certificate.claim);
    out += "\",\"infinite_domain_proven\":";
    out += certificate.infinite_domain_proven ? "true" : "false";
    out += ",\"execution_class\":\"";
    out += json_escape(certificate.execution_class);
    out += "\",\"mode\":\"";
    out += search_mode_name(certificate.mode);
    out += "\",\"input_type\":\"";
    out += certificate.types_known ? type_name(certificate.input_type)
                                   : "unknown";
    out += "\",\"output_type\":\"";
    out += certificate.types_known ? type_name(certificate.output_type)
                                   : "unknown";
    out += "\",\"examples\":{\"train\":";
    out += std::to_string(certificate.train_examples);
    out += ",\"heldout\":";
    out += std::to_string(certificate.heldout_examples);
    out += "},\"domain_sha256\":\"";
    out += json_escape(certificate.domain_sha256);
    out += "\",\"limits\":";
    out += limits_json(certificate.limits);
    out += ",\"stats\":";
    out += stats_json(certificate.stats);
    out += ",\"program\":{\"found\":";
    out += certificate.found ? "true" : "false";
    out += ",\"text\":\"";
    out += json_escape(certificate.program_text);
    out += "\",\"size\":";
    out += std::to_string(certificate.program_size);
    out += ",\"depth\":";
    out += std::to_string(certificate.program_depth);
    out += ",\"sha256\":\"";
    out += json_escape(certificate.program_sha256);
    out += "\"},\"certificate\":{\"equivalent_programs\":";
    out += std::to_string(certificate.equivalent_programs);
    out += ",\"verified_train\":";
    out += std::to_string(certificate.verified_train);
    out += ",\"verified_heldout\":";
    out += std::to_string(certificate.verified_heldout);
    out += "},\"refutations\":";
    out += refutations_json(certificate.refutations);
    out += '}';
    return out;
}

std::string certificate_json(const Certificate & certificate) {
    std::string out = certificate_preimage(certificate);
    const std::string receipt =
        certificate.receipt_sha256.empty()
            ? sha256_hex(out)
            : certificate.receipt_sha256;
    out.pop_back();
    out += ",\"receipt_sha256\":\"";
    out += receipt;
    out += "\"}";
    return out;
}

std::string seal_certificate(Certificate & certificate) {
    certificate.receipt_sha256 =
        sha256_hex(certificate_preimage(certificate));
    return certificate.receipt_sha256;
}

Status verify_certificate_json(std::string_view json,
                               std::string * reason) {
    if (json.size() < 96u ||
        json.rfind("{\"schema\":\"cyber-llama-program-synthesis/1\"", 0u) !=
            0u) {
        if (reason != nullptr) {
            *reason = "schema";
        }
        return Status::NoDataInvalid;
    }
    const std::string marker = ",\"receipt_sha256\":\"";
    const size_t position = json.rfind(marker);
    if (position == std::string_view::npos) {
        if (reason != nullptr) {
            *reason = "receipt-missing";
        }
        return Status::NoDataInvalid;
    }
    const size_t hex_start = position + marker.size();
    if (json.size() != hex_start + 64u + 2u ||
        json[json.size() - 2u] != '"' || json[json.size() - 1u] != '}') {
        if (reason != nullptr) {
            *reason = "receipt-shape";
        }
        return Status::NoDataInvalid;
    }
    const std::string_view receipt = json.substr(hex_start, 64u);
    if (!is_hex_sha256(receipt)) {
        if (reason != nullptr) {
            *reason = "receipt-hex";
        }
        return Status::NoDataInvalid;
    }
    std::string preimage(json.substr(0u, position));
    preimage += '}';
    if (sha256_hex(preimage) != receipt) {
        if (reason != nullptr) {
            *reason = "receipt-mismatch";
        }
        return Status::RedTamper;
    }
    if (reason != nullptr) {
        reason->clear();
    }
    return Status::Ok;
}

Status verify_certificate(const Certificate & certificate,
                          std::string * reason) {
    if (certificate.receipt_sha256.empty()) {
        if (reason != nullptr) {
            *reason = "unsealed";
        }
        return Status::NoDataInvalid;
    }
    if (sha256_hex(certificate_preimage(certificate)) !=
        certificate.receipt_sha256) {
        if (reason != nullptr) {
            *reason = "receipt-mismatch";
        }
        return Status::RedTamper;
    }
    if (reason != nullptr) {
        reason->clear();
    }
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// SHA-256
// ---------------------------------------------------------------------------

std::string sha256_hex(std::string_view data) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
        0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
        0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
        0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
        0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
        0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
        0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
        0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
        0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};

    std::vector<uint8_t> message(data.begin(), data.end());
    const uint64_t bit_length =
        static_cast<uint64_t>(message.size()) * 8u;
    message.push_back(0x80u);
    while (message.size() % 64u != 56u) {
        message.push_back(0u);
    }
    for (int shift = 56; shift >= 0; shift -= 8) {
        message.push_back(static_cast<uint8_t>(
            (bit_length >> static_cast<uint32_t>(shift)) & 0xffu));
    }

    for (size_t offset = 0u; offset < message.size(); offset += 64u) {
        uint32_t w[64];
        for (size_t i = 0u; i < 16u; ++i) {
            const size_t base = offset + 4u * i;
            w[i] = (static_cast<uint32_t>(message[base]) << 24u) |
                   (static_cast<uint32_t>(message[base + 1u]) << 16u) |
                   (static_cast<uint32_t>(message[base + 2u]) << 8u) |
                   static_cast<uint32_t>(message[base + 3u]);
        }
        for (size_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr32(w[i - 15u], 7u) ^
                                rotr32(w[i - 15u], 18u) ^
                                (w[i - 15u] >> 3u);
            const uint32_t s1 = rotr32(w[i - 2u], 17u) ^
                                rotr32(w[i - 2u], 19u) ^
                                (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = h[0];
        uint32_t b = h[1];
        uint32_t c = h[2];
        uint32_t d = h[3];
        uint32_t e = h[4];
        uint32_t f = h[5];
        uint32_t g = h[6];
        uint32_t hh = h[7];
        for (size_t i = 0u; i < 64u; ++i) {
            const uint32_t s1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^
                                rotr32(e, 25u);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t temp1 = hh + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^
                                rotr32(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += hh;
    }

    std::string out;
    out.reserve(64u);
    for (uint32_t word : h) {
        out += hex_u32(word);
    }
    return out;
}

} // namespace program_synthesis
} // namespace cyber_llama
