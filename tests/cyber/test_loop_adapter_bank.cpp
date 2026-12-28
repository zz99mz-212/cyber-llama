// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module loop_adapter_bank; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention (W13 per-loop low-rank adapter bank artifact and runtime design).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 test for cyber_llama::loop_adapter (W13 production closure).
// Classical CPU arithmetic only: no GPU, no quantum mechanism or speedup.

#include "cyber_llama/loop_adapter_bank.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (cond) {                                                          \
            ++g_passed;                                                      \
        } else {                                                             \
            ++g_failed;                                                      \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
        }                                                                    \
    } while (0)

#define CHECK_MSG(cond, msg)                                                 \
    do {                                                                     \
        if (cond) {                                                          \
            ++g_passed;                                                      \
        } else {                                                             \
            ++g_failed;                                                      \
            std::printf("FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, #cond,   \
                        std::string(msg).c_str());                           \
        }                                                                    \
    } while (0)

using cyber_llama::loop_adapter::Bank;
using cyber_llama::loop_adapter::Report;

Bank make_valid_bank() {
    const uint32_t H = 4;
    const uint32_t R = 2;
    const uint32_t P = 3;
    std::vector<double> a(P * R * H);
    std::vector<double> b(P * H * R);
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = 0.125 * static_cast<double>((i % 7) + 1) * ((i % 2) ? -1.0 : 1.0);
    }
    for (std::size_t i = 0; i < b.size(); ++i) {
        b[i] = 0.0625 * static_cast<double>((i % 5) + 1);
    }
    Report report = cyber_llama::loop_adapter::make_bank(
            6, H, 5, P, R, 0.7, a, b,
            cyber_llama::loop_adapter::sha256_hex("parameters"),
            cyber_llama::loop_adapter::sha256_hex("config"),
            cyber_llama::loop_adapter::sha256_hex("dataset"));
    CHECK(report.ok());
    return report.bank;
}

void test_sha256() {
    using cyber_llama::loop_adapter::sha256_hex;
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    // Multi-block input.
    CHECK(sha256_hex(std::string(200, 'a')) ==
          "c2a908d98f5df987ade41b5fce213067efbcc21ef2240212a41e54b5e7c28ae5");
}

void test_roundtrip_and_verify() {
    const Bank bank = make_valid_bank();
    CHECK(cyber_llama::loop_adapter::verify_bank(bank).ok());
    const std::string text = cyber_llama::loop_adapter::serialize_bank(bank);
    const Report parsed = cyber_llama::loop_adapter::deserialize_bank(text);
    CHECK(parsed.ok());
    CHECK(parsed.bank.hidden_dim == 4);
    CHECK(parsed.bank.n_loops == 3);
    CHECK(parsed.bank.adapter_rank == 2);
    CHECK(parsed.bank.bank_sha256 == bank.bank_sha256);
    CHECK(cyber_llama::loop_adapter::serialize_bank(parsed.bank) == text);
    const std::string json = cyber_llama::loop_adapter::bank_receipt_json(parsed.bank);
    CHECK(json.find(bank.bank_sha256) != std::string::npos);
    CHECK(json.find("adapter_a") == std::string::npos);
    CHECK(json.find("loop ") == std::string::npos);
}

void test_typed_failures() {
    using namespace cyber_llama::loop_adapter;
    const Bank bank = make_valid_bank();
    const std::string text = serialize_bank(bank);

    CHECK(deserialize_bank("").token == "NODATA:bank-empty");

    // Unsupported version: rewrite the header version token.
    std::string future = text;
    const std::size_t header = future.find('\n');
    future.replace(0, header, "cyber-llama.loop-adapter-bank 99");
    CHECK(deserialize_bank(future).token == "RED:bank-version");

    // Tamper one weight to another valid hex float: checksum must reject it.
    std::string tampered = text;
    const std::size_t loop_pos = tampered.find("loop 0 a ");
    CHECK(loop_pos != std::string::npos);
    const std::size_t weight_pos = loop_pos + std::string("loop 0 a ").size();
    const std::size_t weight_end = tampered.find(' ', weight_pos);
    CHECK(weight_end != std::string::npos);
    tampered.replace(weight_pos, weight_end - weight_pos, "0x1.0p-1");
    const Report tamper_report = deserialize_bank(tampered);
    CHECK(tamper_report.token == "RED:bank-tamper");

    // Malformed: drop a required line.
    std::string malformed = text;
    const std::size_t alpha_line = malformed.find("alpha ");
    const std::size_t alpha_end = malformed.find('\n', alpha_line);
    malformed.erase(alpha_line, alpha_end - alpha_line + 1);
    CHECK(deserialize_bank(malformed).token == "RED:bank-malformed");

    // Shape mismatch: wrong latent width for the bank.
    std::vector<double> wrong(3, 0.0);
    std::vector<double> out;
    CHECK(apply_adapter(bank, 0, wrong.data(), wrong.size(), out).token ==
          "RED:adapter-dim-mismatch");

    // Loop index with no trained factor pair.
    std::vector<double> hidden(4, 0.0);
    CHECK(apply_adapter(bank, 3, hidden.data(), hidden.size(), out).token ==
          "NODATA:adapter-loop-out-of-range");

    // Non-finite input.
    hidden[1] = std::numeric_limits<double>::quiet_NaN();
    CHECK(apply_adapter(bank, 0, hidden.data(), hidden.size(), out).token ==
          "RED:bank-nonfinite");

    // make_bank rejects a malformed factor length.
    CHECK(!make_bank(6, 4, 5, 3, 2, 0.7, std::vector<double>(5, 0.0),
                     std::vector<double>(8, 0.0))
               .ok());
    // make_bank rejects a non-finite weight.
    std::vector<double> a = bank.adapter_a;
    a[0] = std::numeric_limits<double>::infinity();
    CHECK(make_bank(6, 4, 5, 3, 2, 0.7, a, bank.adapter_b).token ==
          "RED:bank-nonfinite");
    // make_bank rejects a bad version-independent field.
    CHECK(make_bank(6, 0, 5, 3, 2, 0.7, bank.adapter_a, bank.adapter_b).token ==
          "RED:bank-shape");

    // Mutating a parsed bank's checksum is detected.
    Bank mutated = bank;
    mutated.bank_sha256[0] = mutated.bank_sha256[0] == '0' ? '1' : '0';
    CHECK(verify_bank(mutated).token == "RED:bank-tamper");
}

void test_apply_determinism() {
    using namespace cyber_llama::loop_adapter;
    const Bank bank = make_valid_bank();
    std::vector<double> hidden = {0.5, -0.25, 1.0, 0.125};
    std::vector<double> out1;
    std::vector<double> out2;
    CHECK(apply_adapter(bank, 1, hidden.data(), hidden.size(), out1).ok());
    CHECK(apply_adapter(bank, 1, hidden.data(), hidden.size(), out2).ok());
    CHECK(out1 == out2);
    CHECK(out1.size() == hidden.size());
    bool changed = false;
    for (std::size_t i = 0; i < hidden.size(); ++i) {
        if (out1[i] != hidden[i]) changed = true;
        CHECK(std::isfinite(out1[i]));
        // Bounded residual: |out - h| <= 1.
        CHECK(std::fabs(out1[i] - hidden[i]) <= 1.0 + 1e-12);
    }
    CHECK(changed);
    // Different loop index -> different factor pair (non-zero factors here).
    std::vector<double> out3;
    CHECK(apply_adapter(bank, 2, hidden.data(), hidden.size(), out3).ok());
    CHECK(out3 != out1);
    // In-place matches the copying variant.
    std::vector<double> inplace = hidden;
    CHECK(apply_adapter_inplace(bank, 1, inplace).ok());
    CHECK(inplace == out1);
}

void test_file_helpers() {
    using namespace cyber_llama::loop_adapter;
    const Bank bank = make_valid_bank();
    const std::string path = "/tmp/opencode/w13_loop_train2/test_bank.txt";
    const Report saved = save_bank_file(path, bank);
    CHECK(saved.ok());
    const Report loaded = load_bank_file(path);
    CHECK(loaded.ok());
    CHECK(loaded.bank.bank_sha256 == bank.bank_sha256);
    CHECK(load_bank_file(path + ".missing").token == "NODATA:bank-missing");
}

}  // namespace

int main() {
    test_sha256();
    test_roundtrip_and_verify();
    test_typed_failures();
    test_apply_determinism();
    test_file_helpers();
    std::printf("checks: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
