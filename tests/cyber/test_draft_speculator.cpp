// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module draft_speculator; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Synthetic unit test for the deterministic draft-model speculation scheduler.
// Classical CPU only; no quantum claim. Fixtures are generated, not captured.

#include "cyber_llama/draft_speculator.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace ds = cyber_llama::draft_speculator;

namespace {

int g_failures = 0;

void check(bool condition, const char * expression, int line) {
    if (!condition) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
        ++g_failures;
    }
}

#define CHECK(condition) check((condition), #condition, __LINE__)

constexpr int kPeriod = 29;
constexpr int kMul = 7;
constexpr int kAdd = 3;

int pattern_token(std::size_t position) {
    return static_cast<int>(
        (position * static_cast<std::size_t>(kMul) +
         static_cast<std::size_t>(kAdd)) %
        static_cast<std::size_t>(kPeriod));
}

// Deterministic synthetic target: the next token depends only on the absolute
// position, which makes the greedy AR control trivial to reproduce.
class PatternTarget final : public ds::TargetModel {
  public:
    explicit PatternTarget(int mismatch = 0) : mismatch_(mismatch) {}

    ds::VerifyResult verify(const ds::VerifyRequest & request) override {
        ++calls;
        ds::VerifyResult result;
        if (mismatch_ == 5) {
            result.status = ds::Status::NoDataEmpty;
            result.reason = "NODATA:empty";
            return result;
        }
        result.status = ds::Status::Ok;
        const std::size_t positions =
            request.draft.size + (mismatch_ == 1 ? 0u : 1u);
        for (std::size_t i = 0u; i < positions; ++i) {
            Token token = pattern_token(request.prefix.size + i);
            if (mismatch_ == 2 && i == 0u) token = ds::kNoToken;
            result.target_tokens.push_back(token);
        }
        if (mismatch_ == 3) {
            // Categorical payload with a non-finite weight.
            result.target_tokens.clear();
            for (std::size_t i = 0u; i <= request.draft.size; ++i) {
                std::vector<double> probs(
                    static_cast<std::size_t>(kPeriod), 0.0);
                probs[static_cast<std::size_t>(
                    pattern_token(request.prefix.size + i))] = 1.0;
                if (i == 0u) {
                    probs[0] = std::numeric_limits<double>::quiet_NaN();
                }
                result.target_probs.push_back(std::move(probs));
            }
            for (std::size_t i = 0u; i < request.draft.size; ++i) {
                std::vector<double> probs(
                    static_cast<std::size_t>(kPeriod), 0.0);
                probs[static_cast<std::size_t>(
                    pattern_token(request.prefix.size + i))] = 1.0;
                result.draft_probs.push_back(std::move(probs));
            }
        } else if (mismatch_ == 4) {
            // Categorical one-hot payload consistent with the greedy tokens.
            result.target_probs.clear();
            result.draft_probs.clear();
            for (std::size_t i = 0u; i <= request.draft.size; ++i) {
                std::vector<double> probs(
                    static_cast<std::size_t>(kPeriod), 0.0);
                probs[static_cast<std::size_t>(
                    pattern_token(request.prefix.size + i))] = 1.0;
                result.target_probs.push_back(std::move(probs));
            }
            for (std::size_t i = 0u; i < request.draft.size; ++i) {
                std::vector<double> probs(
                    static_cast<std::size_t>(kPeriod), 0.0);
                probs[static_cast<std::size_t>(request.draft.data[i])] = 1.0;
                result.draft_probs.push_back(std::move(probs));
            }
        }
        return result;
    }

    int calls = 0;

  private:
    using Token = ds::Token;
    int mismatch_ = 0;
};

enum class DraftMode { Exact, Wrong, CyclePrefix, Overrun, CancelDuring, NoData };

class PatternDraft final : public ds::DraftModel {
  public:
    PatternDraft(DraftMode mode, ds::Cancellation * cancellation = nullptr)
        : mode_(mode), cancellation_(cancellation) {}

    ds::DraftResult propose(const ds::DraftRequest & request) override {
        ++calls;
        ds::DraftResult result;
        result.status = ds::Status::Ok;
        if (mode_ == DraftMode::NoData) {
            result.status = ds::Status::NoDataEmpty;
            result.reason = "NODATA:empty";
            return result;
        }
        if (mode_ == DraftMode::Overrun) {
            for (std::size_t i = 0u; i <= request.max_tokens; ++i) {
                result.tokens.push_back(pattern_token(request.prefix.size + i));
            }
            return result;
        }
        std::size_t prefix = 0u;
        if (mode_ == DraftMode::CyclePrefix && request.max_tokens > 0u) {
            prefix = static_cast<std::size_t>(request.step % (request.max_tokens + 1u));
        }
        for (std::size_t i = 0u; i < request.max_tokens; ++i) {
            const ds::Token correct = pattern_token(request.prefix.size + i);
            bool match = false;
            switch (mode_) {
                case DraftMode::Exact: match = true; break;
                case DraftMode::Wrong: match = false; break;
                case DraftMode::CyclePrefix: match = i < prefix; break;
                default: match = true; break;
            }
            result.tokens.push_back(match ? correct : correct + 1);
        }
        if (mode_ == DraftMode::CancelDuring && cancellation_ != nullptr) {
            cancellation_->cancelled = true;
        }
        return result;
    }

    int calls = 0;

  private:
    DraftMode mode_;
    ds::Cancellation * cancellation_ = nullptr;
};

ds::SpeculatorConfig base_config() {
    ds::SpeculatorConfig config;
    config.max_draft_len = 4u;
    config.min_draft_len = 4u;
    config.initial_draft_len = 4u;
    config.draft_window = 4u;
    config.mode = ds::AcceptMode::Greedy;
    config.draft_enabled = true;
    return config;
}

std::vector<ds::Token> ar_sequence(std::size_t count) {
    std::vector<ds::Token> tokens;
    tokens.reserve(count);
    for (std::size_t i = 0u; i < count; ++i) {
        tokens.push_back(pattern_token(i));
    }
    return tokens;
}

ds::StepInput step_input(PatternTarget & target, PatternDraft & draft) {
    ds::StepInput input;
    input.target = &target;
    input.draft = &draft;
    return input;
}

void test_sha_and_receipt_chain() {
    CHECK(std::string(ds::execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(ds::scope_note()).find("no quantum") != std::string::npos);
    CHECK(ds::is_hex_sha256(
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    CHECK(!ds::is_hex_sha256("xyz"));
    CHECK(ds::sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(ds::sha256_hex("").size() == ds::kSha256HexBytes);
    CHECK(ds::sha256_hex("abc") != ds::sha256_hex("abd"));
    CHECK(ds::sha256_hex("abc") == ds::sha256_hex("abc"));
    CHECK(ds::receipt_genesis_sha256() == ds::receipt_genesis_sha256());
    CHECK(ds::is_hex_sha256(ds::receipt_genesis_sha256()));

    ds::Receipt receipt;
    receipt.seq = 0u;
    receipt.step = 0u;
    receipt.draft_len = 2u;
    receipt.proposed = 2u;
    receipt.accepted = 1u;
    receipt.rejected = 1u;
    receipt.target_evals = 1u;
    receipt.target_positions = 3u;
    receipt.emitted = {5, 6};
    receipt.prev_receipt_sha256 = ds::receipt_genesis_sha256();
    receipt.receipt_sha256 = ds::compute_receipt_sha256(receipt);

    const std::vector<ds::Receipt> chain{receipt};
    ds::ReceiptVerifyReport report = ds::verify_receipt_chain(chain);
    CHECK(report.ok());
    CHECK(report.rows == 1u);
    CHECK(report.head_sha256 == receipt.receipt_sha256);

    std::vector<ds::Receipt> tampered = chain;
    tampered[0].accepted += 1u;
    report = ds::verify_receipt_chain(tampered);
    CHECK(report.red());
    CHECK(report.status == ds::Status::RedTamper);

    std::vector<ds::Receipt> relinked = chain;
    relinked[0].prev_receipt_sha256 = ds::sha256_hex("bogus");
    report = ds::verify_receipt_chain(relinked);
    CHECK(report.red());
    CHECK(report.status == ds::Status::RedReceipt);

    report = ds::verify_receipt_chain(chain, ds::sha256_hex("other"));
    CHECK(report.red());
    CHECK(report.detail == "head-mismatch");

    report = ds::verify_receipt_chain({});
    CHECK(report.nodata());
    CHECK(report.status == ds::Status::NoDataEmpty);

    CHECK(!ds::receipt_json(receipt).empty());
    CHECK(ds::receipt_json(receipt) == ds::receipt_json(receipt));
}

void test_token_log_append_only() {
    ds::TokenLog log(3u);
    CHECK(log.append(10));
    CHECK(log.append(11));
    CHECK(log.append(12));
    CHECK(!log.append(13)); // hard limit
    CHECK(log.committed() == 0u);
    CHECK(log.scratch() == 3u);

    ds::RollbackDescriptor rollback;
    rollback.mark = 0u;
    rollback.proposed = 3u;
    rollback.accepted = 1u;
    rollback.rejected = 2u;
    CHECK(rollback.valid());
    CHECK(rollback.reclaimed() == 2u);
    CHECK(log.rollback(rollback));
    CHECK(log.committed() == 1u);
    CHECK(log.scratch() == 0u);
    CHECK(log.at(0) == 10);
    CHECK(log.at(1) == ds::kNoToken);
    CHECK(log.storage() == 3u);

    CHECK(log.append(20)); // reuses the retained buffer, no growth
    CHECK(log.commit(1u));
    CHECK(log.at(1) == 20);
    CHECK(log.storage() == 3u);

    ds::RollbackDescriptor bad;
    bad.mark = 0u;
    bad.proposed = 5u;
    bad.accepted = 1u;
    bad.rejected = 4u;
    CHECK(!log.rollback(bad));

    CHECK(ds::is_hex_sha256(log.sha256()));
    const std::string before = log.sha256();
    CHECK(log.append(30));
    CHECK(log.commit(1u));
    CHECK(log.sha256() != before);
}

void test_ar_equivalence() {
    const std::vector<ds::Token> expected = ar_sequence(64u);

    // Control: the plain greedy AR loop over the same target.
    PatternTarget ar_target;
    std::vector<ds::Token> ar_tokens;
    for (std::size_t i = 0u; i < 64u; ++i) {
        ds::VerifyRequest request;
        request.prefix = ds::TokenSpan{ar_tokens.data(), ar_tokens.size()};
        ds::VerifyResult verified = ar_target.verify(request);
        CHECK(verified.target_tokens.size() == 1u);
        ar_tokens.push_back(verified.target_tokens[0]);
    }
    CHECK(ar_tokens == expected);

    // Draft disabled entirely.
    {
        ds::SpeculatorConfig config = base_config();
        config.draft_enabled = false;
        PatternTarget target;
        PatternDraft draft(DraftMode::Exact);
        ds::Speculator speculator(config);
        for (std::size_t i = 0u; i < 64u; ++i) {
            const ds::StepOutput out = speculator.step(step_input(target, draft));
            CHECK(out.status == ds::Status::OkDraftDisabled);
            CHECK(out.emitted.size() == 1u);
        }
        const ds::TokenSpan span = speculator.log().span();
        CHECK(std::vector<ds::Token>(span.data, span.data + span.size) ==
              expected);
        CHECK(speculator.counters().draft_disabled_rounds == 64u);
        CHECK(speculator.counters().draft_rounds == 0u);
        CHECK(speculator.counters().rollbacks == 0u);
        CHECK(speculator.counters().target_evals == 64u);
        CHECK(speculator.counters().target_positions == 64u);
        CHECK(speculator.counters().tokens_emitted == 64u);
        CHECK(draft.calls == 0);
        CHECK(speculator.verify_receipts().ok());
    }

    // Zero draft length with a draft model present: still exact AR.
    {
        ds::SpeculatorConfig config = base_config();
        config.min_draft_len = 0u;
        config.initial_draft_len = 0u;
        PatternTarget target;
        PatternDraft draft(DraftMode::Exact);
        ds::Speculator speculator(config);
        for (std::size_t i = 0u; i < 64u; ++i) {
            const ds::StepOutput out = speculator.step(step_input(target, draft));
            CHECK(out.status == ds::Status::OkDraftDisabled);
        }
        const ds::TokenSpan span = speculator.log().span();
        CHECK(std::vector<ds::Token>(span.data, span.data + span.size) ==
              expected);
        CHECK(speculator.counters().target_evals == 64u);
        CHECK(draft.calls == 0);
    }

    // generate() with the draft disabled reports OK:draft-disabled.
    {
        ds::SpeculatorConfig config = base_config();
        config.draft_enabled = false;
        ds::RunInput input;
        PatternTarget target;
        PatternDraft draft(DraftMode::Exact);
        input.target = &target;
        input.draft = &draft;
        input.max_tokens = 64u;
        const ds::RunResult run = ds::generate(input, config);
        CHECK(run.status == ds::Status::OkDraftDisabled);
        CHECK(run.tokens == expected);
        CHECK(run.target_eval_speedup == 1.0);
        CHECK(run.target_position_ratio == 1.0);
        CHECK(run.receipt_chain_ok);
    }
}

void test_high_acceptance_speedup() {
    ds::SpeculatorConfig config = base_config();
    ds::RunInput input;
    PatternTarget target;
    PatternDraft draft(DraftMode::Exact);
    input.target = &target;
    input.draft = &draft;
    input.max_tokens = 64u;
    const ds::RunResult run = ds::generate(input, config);

    CHECK(run.status == ds::Status::Ok);
    CHECK(run.speedup_claimed);
    CHECK(run.target_eval_speedup > 1.5);
    CHECK(run.target_position_ratio <= 1.0 + 1e-12);
    CHECK(run.target_position_ratio > 0.95);
    CHECK(run.modeled_cost_speedup > 1.0);
    CHECK(run.counters.draft_tokens_accepted > 0u);
    CHECK(run.counters.draft_tokens_rejected == 0u);
    CHECK(run.counters.rollbacks == 0u);
    CHECK(run.counters.target_evals == static_cast<uint64_t>(run.steps));
    CHECK(target.calls == static_cast<int>(run.counters.target_evals));
    CHECK(run.tokens.size() >= 64u);
    CHECK(run.tokens == ar_sequence(run.tokens.size()));
    CHECK(run.receipt_chain_ok);

    // Matched AR control on the same fixture.
    ds::SpeculatorConfig ar_config = config;
    ar_config.draft_enabled = false;
    PatternTarget ar_target;
    PatternDraft ar_draft(DraftMode::Exact);
    ds::RunInput ar_input;
    ar_input.target = &ar_target;
    ar_input.draft = &ar_draft;
    ar_input.max_tokens = run.tokens.size();
    const ds::RunResult ar_run = ds::generate(ar_input, ar_config);
    CHECK(ar_run.tokens == run.tokens);
    CHECK(ar_run.counters.target_evals > run.counters.target_evals);
    CHECK(ar_run.counters.target_positions == run.counters.target_positions);
}

void test_honest_negative_control() {
    ds::SpeculatorConfig config = base_config();
    ds::RunInput input;
    PatternTarget target;
    PatternDraft draft(DraftMode::Wrong);
    input.target = &target;
    input.draft = &draft;
    input.max_tokens = 32u;
    const ds::RunResult run = ds::generate(input, config);

    CHECK(run.status == ds::Status::OkNoSpeedup);
    CHECK(!run.speedup_claimed);
    CHECK(run.target_eval_speedup <= 1.0 + 1e-12);
    CHECK(std::abs(run.target_eval_speedup - 1.0) < 1e-12);
    CHECK(run.target_position_ratio < 0.5);
    CHECK(run.modeled_cost_speedup < 1.0);
    CHECK(run.counters.draft_tokens_accepted == 0u);
    CHECK(run.counters.draft_tokens_rejected ==
          run.counters.draft_tokens_proposed);
    CHECK(run.counters.rollbacks == run.counters.draft_rounds);
    CHECK(run.counters.target_positions == 5u * run.counters.target_evals);
    CHECK(run.tokens == ar_sequence(run.tokens.size()));
}

void test_aimd_controller() {
    // Sustained acceptance grows the draft length up to the cap.
    {
        ds::SpeculatorConfig config = base_config();
        config.max_draft_len = 8u;
        config.min_draft_len = 1u;
        config.initial_draft_len = 1u;
        config.draft_window = 2u;
        PatternTarget target;
        PatternDraft draft(DraftMode::Exact);
        ds::Speculator speculator(config);
        for (int i = 0; i < 30; ++i) {
            const ds::StepOutput out = speculator.step(step_input(target, draft));
            CHECK(out.status == ds::Status::Ok);
        }
        CHECK(speculator.draft_len() == 8u);
        CHECK(speculator.counters().acceptance_rate() == 1.0);
    }
    // Sustained rejection shrinks it down to the floor.
    {
        ds::SpeculatorConfig config = base_config();
        config.max_draft_len = 8u;
        config.min_draft_len = 1u;
        config.initial_draft_len = 8u;
        config.draft_window = 2u;
        PatternTarget target;
        PatternDraft draft(DraftMode::Wrong);
        ds::Speculator speculator(config);
        for (int i = 0; i < 30; ++i) {
            const ds::StepOutput out = speculator.step(step_input(target, draft));
            CHECK(out.status == ds::Status::Ok);
        }
        CHECK(speculator.draft_len() == 1u);
        CHECK(speculator.counters().acceptance_rate() == 0.0);
    }
}

void test_rollback_invariants() {
    ds::SpeculatorConfig config = base_config();
    PatternTarget target;
    PatternDraft draft(DraftMode::CyclePrefix);
    ds::Speculator speculator(config);
    std::vector<ds::Token> concatenated;
    for (int i = 0; i < 40; ++i) {
        const std::size_t committed_before = speculator.log().committed();
        const ds::StepOutput out = speculator.step(step_input(target, draft));
        CHECK(out.status == ds::Status::Ok);
        CHECK(out.rollback.valid());
        CHECK(out.rollback.mark == committed_before);
        CHECK(out.rollback.accepted + out.rollback.rejected ==
              out.rollback.proposed);
        CHECK(out.emitted.size() == out.rollback.accepted + 1u);
        CHECK(speculator.log().committed() ==
              speculator.counters().tokens_emitted);
        // The uncommitted storage tail stays bounded by the draft length.
        CHECK(speculator.log().storage() >= speculator.log().committed());
        CHECK(speculator.log().storage() - speculator.log().committed() <=
              config.max_draft_len);
        CHECK(out.has_receipt);
        CHECK(out.receipt.receipt_sha256 ==
              ds::compute_receipt_sha256(out.receipt));
        concatenated.insert(concatenated.end(), out.emitted.begin(),
                            out.emitted.end());
    }
    const ds::TokenSpan span = speculator.log().span();
    CHECK(std::vector<ds::Token>(span.data, span.data + span.size) ==
          concatenated);
    CHECK(concatenated == ar_sequence(concatenated.size()));
    CHECK(speculator.counters().rollbacks > 0u);
    CHECK(speculator.counters().draft_tokens_rejected > 0u);
    CHECK(speculator.verify_receipts().ok());
    CHECK(sizeof(ds::RollbackDescriptor) <= 64u); // fixed-size, no heap state
}

void test_guards_and_typed_failures() {
    // Missing target / draft / sampler.
    {
        ds::Speculator speculator(base_config());
        ds::StepInput input;
        const ds::StepOutput out = speculator.step(input);
        CHECK(out.status == ds::Status::NoDataAbsent);
        CHECK(out.reason == "absent:target");
    }
    {
        ds::Speculator speculator(base_config());
        PatternTarget target;
        ds::StepInput input;
        input.target = &target;
        const ds::StepOutput out = speculator.step(input);
        CHECK(out.status == ds::Status::NoDataAbsent);
        CHECK(out.reason == "absent:draft");
    }
    {
        ds::SpeculatorConfig config = base_config();
        config.mode = ds::AcceptMode::Categorical;
        ds::Speculator speculator(config);
        PatternTarget target(4);
        PatternDraft draft(DraftMode::Exact);
        ds::StepInput input = step_input(target, draft);
        const ds::StepOutput out = speculator.step(input);
        CHECK(out.status == ds::Status::NoDataAbsent);
        CHECK(out.reason == "absent:sampler");
    }

    // Pre-set cancellation: no work, no receipt.
    {
        ds::Speculator speculator(base_config());
        PatternTarget target;
        PatternDraft draft(DraftMode::Exact);
        ds::Cancellation cancellation;
        cancellation.cancelled = true;
        ds::StepInput input = step_input(target, draft);
        input.cancellation = &cancellation;
        const ds::StepOutput out = speculator.step(input);
        CHECK(out.status == ds::Status::NoDataCancelled);
        CHECK(out.cancelled);
        CHECK(speculator.log().committed() == 0u);
        CHECK(speculator.receipts().empty());
        CHECK(target.calls == 0);
        CHECK(draft.calls == 0);
    }

    // Cancellation raised during drafting: scratch discarded, no target call.
    {
        ds::Speculator speculator(base_config());
        PatternTarget target;
        ds::Cancellation cancellation;
        PatternDraft draft(DraftMode::CancelDuring, &cancellation);
        ds::StepInput input = step_input(target, draft);
        input.cancellation = &cancellation;
        const ds::StepOutput out = speculator.step(input);
        CHECK(out.status == ds::Status::NoDataCancelled);
        CHECK(speculator.log().committed() == 0u);
        CHECK(speculator.log().scratch() == 0u);
        CHECK(target.calls == 0);
        CHECK(speculator.receipts().empty());
    }

    // Step budget.
    {
        ds::SpeculatorConfig config = base_config();
        config.budget.max_steps = 2u;
        ds::Speculator speculator(config);
        PatternTarget target;
        PatternDraft draft(DraftMode::Exact);
        CHECK(speculator.step(step_input(target, draft)).status ==
              ds::Status::Ok);
        CHECK(speculator.step(step_input(target, draft)).status ==
              ds::Status::Ok);
        const ds::StepOutput out = speculator.step(step_input(target, draft));
        CHECK(out.status == ds::Status::NoDataBudget);
        CHECK(out.budget_exhausted);
        CHECK(out.reason == "budget:steps");
    }

    // Target-evaluation budget.
    {
        ds::SpeculatorConfig config = base_config();
        config.budget.max_target_evals = 1u;
        ds::Speculator speculator(config);
        PatternTarget target;
        PatternDraft draft(DraftMode::Exact);
        CHECK(speculator.step(step_input(target, draft)).status ==
              ds::Status::Ok);
        const ds::StepOutput out = speculator.step(step_input(target, draft));
        CHECK(out.status == ds::Status::NoDataBudget);
        CHECK(out.reason == "budget:target-evals");
    }

    // Modeled cost budget.
    {
        ds::SpeculatorConfig config = base_config();
        config.budget.max_cost_milli_units = 1000u; // one round costs 7000
        ds::Speculator speculator(config);
        PatternTarget target;
        PatternDraft draft(DraftMode::Exact);
        const ds::StepOutput out = speculator.step(step_input(target, draft));
        CHECK(out.status == ds::Status::NoDataBudget);
        CHECK(out.reason == "budget:cost");
    }

    // Virtual-tick deadline.
    {
        ds::SpeculatorConfig config = base_config();
        config.budget.deadline_ticks = 3u;
        ds::Speculator speculator(config);
        PatternTarget target;
        PatternDraft draft(DraftMode::Exact);
        ds::StepInput input = step_input(target, draft);
        input.now_ticks = 3u;
        const ds::StepOutput out = speculator.step(input);
        CHECK(out.status == ds::Status::NoDataTimeout);
        CHECK(out.timed_out);
    }

    // Invalid and non-finite configuration.
    {
        std::string reason;
        ds::SpeculatorConfig config = base_config();
        config.min_draft_len = 5u; // > max
        CHECK(ds::validate_config(config, &reason) ==
              ds::Status::NoDataInvalidConfig);
        CHECK(reason == "invalid-config:min-gt-max");
        config = base_config();
        config.cost.verify_base_cost = std::numeric_limits<double>::quiet_NaN();
        CHECK(ds::validate_config(config, &reason) ==
              ds::Status::NoDataNonFinite);
        CHECK(reason == "nonfinite:cost");
        config = base_config();
        config.aimd_increase_threshold =
            std::numeric_limits<double>::infinity();
        CHECK(ds::validate_config(config, &reason) ==
              ds::Status::NoDataNonFinite);
        CHECK(reason == "nonfinite:aimd");
        ds::Speculator speculator(base_config());
        PatternTarget target;
        PatternDraft draft(DraftMode::Exact);
        CHECK(speculator.step(step_input(target, draft)).status ==
              ds::Status::Ok);
        CHECK(speculator.configure(base_config(), &reason) ==
              ds::Status::NoDataInvalidConfig);
        CHECK(reason == "invalid-config:already-used");
    }

    // Target position mismatch and invalid token.
    {
        ds::Speculator speculator(base_config());
        PatternTarget target(1); // one token short
        PatternDraft draft(DraftMode::Exact);
        const ds::StepOutput out = speculator.step(step_input(target, draft));
        CHECK(out.status == ds::Status::RedMismatch);
        CHECK(out.reason == "mismatch:target-positions");
        CHECK(speculator.log().committed() == 0u);
        CHECK(speculator.log().scratch() == 0u);
        CHECK(speculator.receipts().empty());
    }
    {
        ds::Speculator speculator(base_config());
        PatternTarget target(2); // kNoToken
        PatternDraft draft(DraftMode::Exact);
        const ds::StepOutput out = speculator.step(step_input(target, draft));
        CHECK(out.status == ds::Status::RedMismatch);
        CHECK(out.reason == "mismatch:target-token");
    }

    // Draft overrun is a RED invariant, not silent truncation.
    {
        ds::Speculator speculator(base_config());
        PatternTarget target;
        PatternDraft draft(DraftMode::Overrun);
        const ds::StepOutput out = speculator.step(step_input(target, draft));
        CHECK(out.status == ds::Status::RedInvariant);
        CHECK(out.reason == "invariant:draft-overrun");
        CHECK(target.calls == 0);
    }

    // Typed NODATA from the draft propagates before any target call.
    {
        ds::Speculator speculator(base_config());
        PatternTarget target;
        PatternDraft draft(DraftMode::NoData);
        const ds::StepOutput out = speculator.step(step_input(target, draft));
        CHECK(out.status == ds::Status::NoDataEmpty);
        CHECK(target.calls == 0);
        CHECK(speculator.log().committed() == 0u);
    }

    // Typed NODATA from the target propagates and commits nothing.
    {
        ds::Speculator speculator(base_config());
        PatternTarget target(5);
        PatternDraft draft(DraftMode::Exact);
        const ds::StepOutput out = speculator.step(step_input(target, draft));
        CHECK(out.status == ds::Status::NoDataEmpty);
        CHECK(speculator.log().committed() == 0u);
        CHECK(speculator.log().scratch() == 0u);
        CHECK(speculator.receipts().empty());
    }

    // Non-finite target distribution in categorical mode.
    {
        ds::SpeculatorConfig config = base_config();
        config.mode = ds::AcceptMode::Categorical;
        ds::Speculator speculator(config);
        PatternTarget target(3);
        PatternDraft draft(DraftMode::Exact);
        ds::SplitMix64Sampler sampler(7u);
        ds::StepInput input = step_input(target, draft);
        input.sampler = &sampler;
        const ds::StepOutput out = speculator.step(input);
        CHECK(out.status == ds::Status::NoDataNonFinite);
        CHECK(out.reason == "nonfinite:target-probs");
    }
}

void test_categorical_equivalence() {
    ds::SpeculatorConfig config = base_config();
    config.mode = ds::AcceptMode::Categorical;
    config.min_draft_len = 2u;
    config.max_draft_len = 2u;
    config.initial_draft_len = 2u;
    ds::RunInput input;
    PatternTarget target(4);
    PatternDraft draft(DraftMode::Exact);
    ds::SplitMix64Sampler sampler(0x1234u);
    input.target = &target;
    input.draft = &draft;
    input.sampler = &sampler;
    input.max_tokens = 24u;
    const ds::RunResult run = ds::generate(input, config);
    CHECK(run.status == ds::Status::Ok);
    CHECK(run.tokens == ar_sequence(run.tokens.size()));
    CHECK(run.counters.draft_tokens_rejected == 0u);

    // Same seed, same stream -> identical result (determinism).
    PatternTarget target2(4);
    PatternDraft draft2(DraftMode::Exact);
    ds::SplitMix64Sampler sampler2(0x1234u);
    ds::RunInput input2 = input;
    input2.target = &target2;
    input2.draft = &draft2;
    input2.sampler = &sampler2;
    const ds::RunResult run2 = ds::generate(input2, config);
    CHECK(run2.tokens == run.tokens);
    CHECK(run2.head_receipt_sha256 == run.head_receipt_sha256);
    CHECK(run2.counters.target_evals == run.counters.target_evals);
}

void test_generate_stops() {
    // Deadline stops a long run; committed receipts still match the log.
    ds::SpeculatorConfig config = base_config();
    config.budget.deadline_ticks = 5u;
    ds::RunInput input;
    PatternTarget target;
    PatternDraft draft(DraftMode::Exact);
    input.target = &target;
    input.draft = &draft;
    input.max_tokens = 100u;
    const ds::RunResult run = ds::generate(input, config);
    CHECK(run.status == ds::Status::NoDataTimeout);
    CHECK(!run.speedup_claimed);
    CHECK(!run.tokens.empty());
    CHECK(run.tokens.size() < 100u);
    CHECK(run.receipts.size() == run.steps);
    std::vector<ds::Token> joined;
    for (const ds::Receipt & receipt : run.receipts) {
        joined.insert(joined.end(), receipt.emitted.begin(),
                      receipt.emitted.end());
    }
    CHECK(joined == run.tokens);
    CHECK(run.receipt_chain_ok);

    // Pre-set cancellation stops before any work.
    ds::Cancellation cancellation;
    cancellation.cancelled = true;
    ds::RunInput cancelled_input = input;
    cancelled_input.cancellation = &cancellation;
    cancelled_input.max_tokens = 10u;
    cancelled_input.draft = &draft;
    const ds::RunResult cancelled =
        ds::generate(cancelled_input, base_config());
    CHECK(cancelled.status == ds::Status::NoDataCancelled);
    CHECK(cancelled.tokens.empty());
    CHECK(cancelled.counters.target_evals == 0u);
}

void test_determinism_and_tamper() {
    ds::SpeculatorConfig config = base_config();
    ds::RunInput input;
    PatternTarget target;
    PatternDraft draft(DraftMode::CyclePrefix);
    input.target = &target;
    input.draft = &draft;
    input.max_tokens = 20u;
    const ds::RunResult run = ds::generate(input, config);

    PatternTarget target2;
    PatternDraft draft2(DraftMode::CyclePrefix);
    ds::RunInput input2 = input;
    input2.target = &target2;
    input2.draft = &draft2;
    const ds::RunResult run2 = ds::generate(input2, config);
    CHECK(run.tokens == run2.tokens);
    CHECK(run.head_receipt_sha256 == run2.head_receipt_sha256);
    CHECK(run.counters.tokens_emitted == run2.counters.tokens_emitted);
    CHECK(run.counters.target_evals == run2.counters.target_evals);
    CHECK(run.counters.draft_tokens_accepted ==
          run2.counters.draft_tokens_accepted);

    CHECK(ds::verify_receipt_chain(run.receipts).ok());
    std::vector<ds::Receipt> tampered = run.receipts;
    CHECK(!tampered.empty());
    tampered[0].emitted.push_back(999);
    const ds::ReceiptVerifyReport report = ds::verify_receipt_chain(tampered);
    CHECK(report.red());
    CHECK(report.status == ds::Status::RedTamper);

    std::vector<ds::Receipt> truncated = run.receipts;
    truncated.pop_back();
    const ds::ReceiptVerifyReport truncated_report =
        ds::verify_receipt_chain(truncated, run.head_receipt_sha256);
    CHECK(truncated_report.red());
    CHECK(truncated_report.detail == "head-mismatch");
}

} // namespace

int main() {
    test_sha_and_receipt_chain();
    test_token_log_append_only();
    test_ar_equivalence();
    test_high_acceptance_speedup();
    test_honest_negative_control();
    test_aimd_controller();
    test_rollback_invariants();
    test_guards_and_typed_failures();
    test_categorical_equivalence();
    test_generate_stops();
    test_determinism_and_tamper();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("draft_speculator: all checks passed\n");
    return 0;
}
