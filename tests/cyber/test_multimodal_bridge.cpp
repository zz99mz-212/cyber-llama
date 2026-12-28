// Standalone C++17 unit test for cyber_llama::mmbridge (multimodal bridge).
// Zero external test framework dependencies.
//
// All fixtures, weights and token vectors are SYNTHETIC. Covers: descriptor
// validation, projector shape/type metadata, valid image/audio/video plans
// with tile placement/chunking, dimension/context/budget/missing-projector
// rejections, text-only control, linear projection consistency/round-trip and
// linearity properties, tanh MLP-like projection reference parity, finite /
// norm / scale guards, determinism, tamper detection and receipts.
//
// No quantum algorithm or quantum speedup claim is made.

#include "cyber_llama/multimodal_bridge.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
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

using namespace cyber_llama::mmbridge;

bool approx(double a, double b, double tol = 1e-5) {
    return std::fabs(a - b) <= tol;
}

bool is_hex64(const std::string & s) {
    if (s.size() != 64u) {
        return false;
    }
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

struct ImageFixture {
    ModalityDescriptor desc;
    ProjectorSpec proj;
    TextModelInfo text;
    TileConfig tiles;
    ModalityRights rights;
    MultimodalPolicy policy;
};

ImageFixture make_image_fixture() {
    ImageFixture f;
    f.desc.modality = Modality::Image;
    f.desc.width = 64;
    f.desc.height = 64;
    f.desc.patch_size = 16;
    f.desc.frames = 1;
    f.desc.patch_count = 16;
    f.desc.embed_dim = 8;
    f.desc.merge_factor = 2;
    f.desc.alignment = AlignmentMethod::SpatialMerge;
    f.desc.merge = MergeMethod::Prefix;
    f.desc.token_budget = 8;

    f.proj.present = true;
    f.proj.architecture = ProjectorArchitecture::Linear;
    f.proj.weight_type = ProjectorTensorType::F16;
    f.proj.in_dim = 8;
    f.proj.out_dim = 16;
    f.proj.mlp_hidden = 0;
    f.proj.has_bias = true;
    // w1 16*8 f16 = 256 bytes; bias 16 f16 = 32 bytes.
    f.proj.tensor_bytes = 288;
    CHECK(bind_projector_spec(f.proj) == MmStatus::Ok);

    f.text.hidden_dim = 16;
    f.text.n_ctx = 128;
    f.text.text_tokens = 10;
    f.text.reserve_tokens = 8;

    f.tiles.tile_size = 32;
    f.tiles.tile_overlap = 0;
    f.tiles.max_tiles = 4;

    f.rights.allow_image = true;
    f.rights.allow_audio = false;
    f.rights.allow_video = false;
    return f;
}

void test_vocab_and_digests() {
    CHECK(mm_execution_class() != nullptr);
    CHECK(std::string(mm_execution_class()) == "classical-cpu-deterministic");

    CHECK(std::string(mm_status_reason(MmStatus::Ok)) == "OK");
    CHECK(std::string(mm_status_reason(MmStatus::MissingProjector)) ==
          "NODATA:missing-projector");
    CHECK(std::string(mm_status_reason(MmStatus::UnsupportedModality)) ==
          "NODATA:unsupported-modality");
    CHECK(std::string(mm_status_reason(MmStatus::UnsupportedProjector)) ==
          "NODATA:unsupported-projector");
    CHECK(std::string(mm_status_reason(MmStatus::ShapeMismatch)) ==
          "RED:shape-mismatch");
    CHECK(std::string(mm_status_reason(MmStatus::DimensionMismatch)) ==
          "RED:dimension-mismatch");
    CHECK(std::string(mm_status_reason(MmStatus::ContextOverrun)) ==
          "RED:context-overrun");
    CHECK(std::string(mm_status_reason(MmStatus::TamperDetected)) ==
          "RED:tamper-detected");

    CHECK(std::string(modality_name(Modality::Image)) == "image");
    CHECK(std::string(modality_name(Modality::Audio)) == "audio");
    CHECK(std::string(modality_name(Modality::Video)) == "video");
    CHECK(std::string(modality_name(Modality::Unknown)) == "unknown");
    CHECK(std::string(alignment_method_name(AlignmentMethod::MlpResampler)) ==
          "mlp-resampler");
    CHECK(std::string(merge_method_name(MergeMethod::Splice)) == "splice");
    CHECK(std::string(projector_architecture_name(ProjectorArchitecture::Mlp)) ==
          "mlp");
    CHECK(std::string(projector_tensor_type_name(ProjectorTensorType::Q8_0)) ==
          "q8_0");
    CHECK(projector_tensor_bits(ProjectorTensorType::F32) == 32);
    CHECK(projector_tensor_bits(static_cast<ProjectorTensorType>(99)) == 0);

    // SHA-256 known vector: SHA256("abc").
    CHECK(mm_sha256_hex(std::string("abc")) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    // Canonical projector spec + digest are deterministic.
    ImageFixture f = make_image_fixture();
    const std::string j1 = projector_spec_canonical_json(f.proj);
    const std::string j2 = projector_spec_canonical_json(f.proj);
    CHECK(j1 == j2);
    CHECK(j1.find("\"schema\":\"cyber.multimodal_bridge.projector.v1\"") !=
          std::string::npos);
    CHECK(j1.find(std::string("\"tensor_sha\"")) == std::string::npos);
    CHECK(is_hex64(projector_spec_sha(f.proj)));
    CHECK(projector_spec_sha(f.proj) == f.proj.tensor_sha);

    uint64_t bytes = 0;
    CHECK(projector_expected_tensor_bytes(f.proj, bytes) == MmStatus::Ok);
    CHECK(bytes == 288u);

    // Q8_0 block accounting: 32 elements -> 34 bytes.
    ProjectorSpec q;
    q.present = true;
    q.architecture = ProjectorArchitecture::Linear;
    q.weight_type = ProjectorTensorType::Q8_0;
    q.in_dim = 1;
    q.out_dim = 32;
    q.has_bias = false;
    CHECK(projector_expected_tensor_bytes(q, bytes) == MmStatus::Ok);
    CHECK(bytes == 34u);
}

void test_valid_plans_and_tiles() {
    ImageFixture f = make_image_fixture();
    ModalityPlan p;
    CHECK(plan_multimodal(f.desc, f.proj, f.text, f.tiles, f.rights, f.policy, p) ==
          MmStatus::Ok);
    CHECK(p.status == MmStatus::Ok);
    CHECK(p.reason == "OK");
    CHECK(p.allowed);
    CHECK(!p.text_only_control);
    CHECK(p.raw_tokens == 16u);
    CHECK(p.merged_tokens == 4u); // 16 / (2*2)
    CHECK(p.projected_tokens == 4u);
    CHECK(p.text_tokens == 10u);
    CHECK(p.reserve_tokens == 8u);
    CHECK(p.n_ctx == 128u);
    CHECK(p.context_remaining == 106u); // 128 - 10 - 8 - 4
    CHECK(p.token_budget == 8u);        // descriptor cap
    CHECK(p.tile_count == 4u);
    CHECK(p.tiles.size() == 4u);
    CHECK(p.gate_mask == 255u); // all 8 gate bits passed
    CHECK(is_hex64(p.projector_sha));
    CHECK(p.projector_sha == f.proj.tensor_sha);
    CHECK(is_hex64(p.plan_sha));
    CHECK(verify_plan(p) == MmStatus::Ok);

    // 2x2 tile grid over 64x64 with 32x32 tiles, 1 token per tile.
    CHECK(p.tiles[0].index == 0u && p.tiles[0].frame == 0u);
    CHECK(p.tiles[0].x == 0u && p.tiles[0].y == 0u);
    CHECK(p.tiles[0].w == 32u && p.tiles[0].h == 32u);
    CHECK(p.tiles[1].x == 32u && p.tiles[1].y == 0u);
    CHECK(p.tiles[2].x == 0u && p.tiles[2].y == 32u);
    CHECK(p.tiles[3].x == 32u && p.tiles[3].y == 32u);
    for (uint32_t i = 0; i < 4; ++i) {
        CHECK(p.tiles[i].token_offset == i);
        CHECK(p.tiles[i].token_count == 1u);
    }

    // Deterministic plan digest across repeated calls.
    ModalityPlan p2;
    CHECK(plan_multimodal(f.desc, f.proj, f.text, f.tiles, f.rights, f.policy, p2) ==
          MmStatus::Ok);
    CHECK(p.plan_sha == p2.plan_sha);
    CHECK(plan_canonical_json(p) == plan_canonical_json(p2));

    // Overlapping tiles with clipped last column/row: 50x50, tile 32, overlap 8,
    // step 24 -> positions 0,24 => 2x2 tiles; last tile clipped to 26x26.
    {
        ImageFixture g = make_image_fixture();
        g.desc.width = 50;
        g.desc.height = 50;
        g.desc.patch_size = 25; // 2x2 = 4 patches
        g.desc.patch_count = 4;
        g.desc.merge_factor = 1;
        g.desc.token_budget = 8;
        g.tiles.tile_size = 32;
        g.tiles.tile_overlap = 8;
        g.tiles.max_tiles = 4;
        ModalityPlan q;
        CHECK(plan_multimodal(g.desc, g.proj, g.text, g.tiles, g.rights, g.policy, q) ==
              MmStatus::Ok);
        CHECK(q.raw_tokens == 4u);
        CHECK(q.projected_tokens == 4u);
        CHECK(q.tile_count == 4u);
        CHECK(q.tiles[0].x == 0u && q.tiles[0].y == 0u);
        CHECK(q.tiles[0].w == 32u && q.tiles[0].h == 32u);
        CHECK(q.tiles[3].x == 24u && q.tiles[3].y == 24u);
        CHECK(q.tiles[3].w == 26u && q.tiles[3].h == 26u);
    }

    // Video: 32x32, patch 16 => 4 patches/frame, 2 frames => 8 raw tokens.
    {
        ImageFixture g = make_image_fixture();
        g.desc.modality = Modality::Video;
        g.desc.width = 32;
        g.desc.height = 32;
        g.desc.patch_size = 16;
        g.desc.frames = 2;
        g.desc.patch_count = 8;
        g.desc.merge_factor = 1;
        g.desc.alignment = AlignmentMethod::LinearPatch;
        g.desc.merge = MergeMethod::Interleave;
        g.desc.token_budget = 16;
        g.tiles.tile_size = 0;
        g.tiles.tile_overlap = 0;
        g.tiles.max_tiles = 4;
        g.rights.allow_image = false;
        g.rights.allow_video = true;
        ModalityPlan q;
        CHECK(plan_multimodal(g.desc, g.proj, g.text, g.tiles, g.rights, g.policy, q) ==
              MmStatus::Ok);
        CHECK(q.raw_tokens == 8u);
        CHECK(q.projected_tokens == 8u);
        CHECK(q.tile_count == 2u);
        CHECK(q.tiles.size() == 2u);
        CHECK(q.tiles[0].frame == 0u && q.tiles[1].frame == 1u);
        CHECK(q.tiles[0].token_count == 4u && q.tiles[0].token_offset == 0u);
        CHECK(q.tiles[1].token_count == 4u && q.tiles[1].token_offset == 4u);
        CHECK(q.context_remaining == 102u);
    }

    // Audio: 16000 samples, stride 1600 => 10 raw tokens, merge factor 2
    // linearly => 5 projected tokens in a single chunk.
    {
        ImageFixture g = make_image_fixture();
        g.desc.modality = Modality::Audio;
        g.desc.width = 0;
        g.desc.height = 0;
        g.desc.patch_size = 0;
        g.desc.frames = 1;
        g.desc.sample_count = 16000;
        g.desc.audio_frame_stride = 1600;
        g.desc.patch_count = 10;
        g.desc.merge_factor = 2;
        g.desc.alignment = AlignmentMethod::MeanPool;
        g.desc.merge = MergeMethod::Prefix;
        g.desc.token_budget = 0;
        g.rights.allow_image = false;
        g.rights.allow_audio = true;
        ModalityPlan q;
        CHECK(plan_multimodal(g.desc, g.proj, g.text, g.tiles, g.rights, g.policy, q) ==
              MmStatus::Ok);
        CHECK(q.raw_tokens == 10u);
        CHECK(q.projected_tokens == 5u);
        CHECK(q.tile_count == 1u);
        CHECK(q.tiles.size() == 1u);
        CHECK(q.tiles[0].w == 16000u && q.tiles[0].h == 1u);
        CHECK(q.tiles[0].token_count == 5u);
        CHECK(q.context_remaining == 105u);
        CHECK(q.token_budget == 110u); // bounded by remaining context
    }

    // Token chunking uneven split: 5 projected tokens over 4 tiles => 2,1,1,1.
    {
        ImageFixture g = make_image_fixture();
        g.desc.width = 64;
        g.desc.height = 64;
        g.desc.patch_size = 16;
        g.desc.patch_count = 16;
        g.desc.merge_factor = 1; // 16 projected? cap 16
        g.desc.token_budget = 16;
        g.desc.merge_factor = 2; // 4 merged; raise budget no effect
        g.desc.token_budget = 8;
        // Use 80x80 patch 20 -> 16 patches, merge 4 => 4. Instead force 5:
        g.desc.width = 80;
        g.desc.height = 100;
        g.desc.patch_size = 20; // 4x5=20 patches; merge factor 2 => 5 tokens
        g.desc.patch_count = 20;
        g.desc.merge_factor = 2;
        g.desc.token_budget = 8;
        g.tiles.tile_size = 40;
        g.tiles.tile_overlap = 0;
        g.tiles.max_tiles = 4; // 2x3=6 spatial tiles > 4 would fail; use 64
        g.tiles.tile_size = 80; // 1x2 tiles = 2 -> split 3,2
        g.tiles.max_tiles = 4;
        ModalityPlan q;
        CHECK(plan_multimodal(g.desc, g.proj, g.text, g.tiles, g.rights, g.policy, q) ==
              MmStatus::Ok);
        CHECK(q.projected_tokens == 5u);
        CHECK(q.tile_count == 2u);
        CHECK(q.tiles[0].token_count == 3u && q.tiles[0].token_offset == 0u);
        CHECK(q.tiles[1].token_count == 2u && q.tiles[1].token_offset == 3u);
    }
}

void test_rejections() {
    ImageFixture f = make_image_fixture();
    ModalityPlan p;

    // Unsupported modality -> typed NODATA.
    {
        ImageFixture g = f;
        g.desc.modality = Modality::Unknown;
        CHECK(plan_multimodal(g.desc, g.proj, g.text, g.tiles, g.rights, g.policy, p) ==
              MmStatus::UnsupportedModality);
        CHECK(p.reason == "NODATA:unsupported-modality");
        CHECK(!p.allowed && p.projected_tokens == 0u);
        CHECK(is_hex64(p.plan_sha));
    }

    // Missing projector -> typed NODATA.
    {
        ImageFixture g = f;
        g.proj.present = false;
        g.proj.tensor_sha.clear();
        CHECK(plan_multimodal(g.desc, g.proj, g.text, g.tiles, g.rights, g.policy, p) ==
              MmStatus::MissingProjector);
        CHECK(p.reason == "NODATA:missing-projector");
        CHECK(!p.allowed && p.projected_tokens == 0u && p.tiles.empty());
        CHECK((p.gate_mask & kMmGateProjector) == 0u);
    }

    // Unsupported projector type / architecture.
    {
        ImageFixture g = f;
        g.proj.weight_type = static_cast<ProjectorTensorType>(99);
        g.proj.tensor_sha.clear();
        CHECK(plan_multimodal(g.desc, g.proj, g.text, g.tiles, g.rights, g.policy, p) ==
              MmStatus::UnsupportedProjector);
        CHECK(p.reason == "NODATA:unsupported-projector");

        ImageFixture h = f;
        h.proj.architecture = static_cast<ProjectorArchitecture>(99);
        h.proj.tensor_sha.clear();
        CHECK(validate_projector_spec(h.proj) == MmStatus::UnsupportedProjector);
    }

    // Dimension mismatch (encoder dim and text hidden dim).
    {
        ImageFixture g = f;
        g.desc.embed_dim = 7;
        CHECK(plan_multimodal(g.desc, g.proj, g.text, g.tiles, g.rights, g.policy, p) ==
              MmStatus::DimensionMismatch);
        CHECK(p.reason == "RED:dimension-mismatch");

        ImageFixture h = f;
        h.text.hidden_dim = 14;
        CHECK(plan_multimodal(h.desc, h.proj, h.text, h.tiles, h.rights, h.policy, p) ==
              MmStatus::DimensionMismatch);
    }

    // Geometry / shape mismatches and malformed metadata.
    {
        ImageFixture g = f;
        g.desc.patch_count = 15;
        CHECK(plan_multimodal(g.desc, g.proj, g.text, g.tiles, g.rights, g.policy, p) ==
              MmStatus::ShapeMismatch);

        ImageFixture h = f;
        h.desc.frames = 2; // image must have exactly one frame
        CHECK(plan_multimodal(h.desc, h.proj, h.text, h.tiles, h.rights, h.policy, p) ==
              MmStatus::ShapeMismatch);

        ImageFixture i = f;
        i.proj.tensor_bytes = 1024; // garbled byte count
        i.proj.tensor_sha.clear();
        CHECK(plan_multimodal(i.desc, i.proj, i.text, i.tiles, i.rights, i.policy, p) ==
              MmStatus::ShapeMismatch);

        ImageFixture j = f;
        j.desc.alignment = AlignmentMethod::MlpResampler; // requires Mlp arch
        CHECK(plan_multimodal(j.desc, j.proj, j.text, j.tiles, j.rights, j.policy, p) ==
              MmStatus::ShapeMismatch);

        ImageFixture k = f;
        k.desc.merge_factor = 0;
        CHECK(plan_multimodal(k.desc, k.proj, k.text, k.tiles, k.rights, k.policy, p) ==
              MmStatus::InvalidArgument);

        ImageFixture l = f;
        l.desc.merge_factor = 9;
        CHECK(plan_multimodal(l.desc, l.proj, l.text, l.tiles, l.rights, l.policy, p) ==
              MmStatus::InvalidArgument);

        ImageFixture m = f;
        m.desc.embed_dim = 0;
        CHECK(plan_multimodal(m.desc, m.proj, m.text, m.tiles, m.rights, m.policy, p) ==
              MmStatus::ShapeMismatch);

        ImageFixture n = f;
        n.tiles.tile_overlap = 32; // must be strictly less than tile_size
        CHECK(plan_multimodal(n.desc, n.proj, n.text, n.tiles, n.rights, n.policy, p) ==
              MmStatus::InvalidArgument);
    }

    // Token budget / policy budget excess.
    {
        ImageFixture g = f;
        g.desc.token_budget = 3; // merged = 4
        CHECK(plan_multimodal(g.desc, g.proj, g.text, g.tiles, g.rights, g.policy, p) ==
              MmStatus::TokenBudgetExceeded);
        CHECK(p.reason == "RED:token-budget-exceeded");

        ImageFixture h = f;
        h.desc.token_budget = 0;
        h.policy.max_total_modality_tokens = 2;
        CHECK(plan_multimodal(h.desc, h.proj, h.text, h.tiles, h.rights, h.policy, p) ==
              MmStatus::TokenBudgetExceeded);
    }

    // Context overrun.
    {
        ImageFixture g = f;
        g.text.n_ctx = 20; // 20 - 10 - 8 = 2 < 4 merged
        CHECK(plan_multimodal(g.desc, g.proj, g.text, g.tiles, g.rights, g.policy, p) ==
              MmStatus::ContextOverrun);
        CHECK(p.reason == "RED:context-overrun");

        ImageFixture h = f;
        h.text.text_tokens = 121; // text + reserve = 129 > 128
        CHECK(plan_multimodal(h.desc, h.proj, h.text, h.tiles, h.rights, h.policy, p) ==
              MmStatus::ContextOverrun);
    }

    // Tile budget exceeded.
    {
        ImageFixture g = f;
        g.tiles.max_tiles = 2; // 4 tiles needed
        CHECK(plan_multimodal(g.desc, g.proj, g.text, g.tiles, g.rights, g.policy, p) ==
              MmStatus::TileBudgetExceeded);
        CHECK(p.reason == "RED:tile-budget-exceeded");
    }

    // Rights / signed-command gates.
    {
        ImageFixture g = f;
        g.rights = ModalityRights{};
        CHECK(plan_multimodal(g.desc, g.proj, g.text, g.tiles, g.rights, g.policy, p) ==
              MmStatus::RightsDenied);
        CHECK(p.reason == "RED:rights-denied");

        ImageFixture h = f;
        h.policy.require_signed_command = true;
        h.policy.signed_command = false;
        CHECK(plan_multimodal(h.desc, h.proj, h.text, h.tiles, h.rights, h.policy, p) ==
              MmStatus::GateDenied);
        CHECK(p.reason == "RED:gate-denied");

        h.policy.signed_command = true;
        CHECK(plan_multimodal(h.desc, h.proj, h.text, h.tiles, h.rights, h.policy, p) ==
              MmStatus::Ok);
    }

    // Text model envelope invalid.
    {
        ImageFixture g = f;
        g.text.hidden_dim = 0;
        CHECK(plan_multimodal(g.desc, g.proj, g.text, g.tiles, g.rights, g.policy, p) ==
              MmStatus::InvalidArgument);
    }
}

void test_control_plan() {
    ImageFixture f = make_image_fixture();
    ModalityPlan mp;
    CHECK(plan_multimodal(f.desc, f.proj, f.text, f.tiles, f.rights, f.policy, mp) ==
          MmStatus::Ok);

    ModalityPlan ctrl;
    CHECK(plan_text_only_control(f.desc, f.text, ctrl) == MmStatus::Ok);
    CHECK(ctrl.status == MmStatus::Ok);
    CHECK(ctrl.allowed);
    CHECK(ctrl.text_only_control);
    CHECK(ctrl.projected_tokens == 0u);
    CHECK(ctrl.raw_tokens == 0u && ctrl.merged_tokens == 0u);
    CHECK(ctrl.tile_count == 0u && ctrl.tiles.empty());
    CHECK(ctrl.context_remaining == 110u); // 128 - 10 - 8
    CHECK(ctrl.token_budget == 110u);
    CHECK(ctrl.gate_mask == kMmGateContext);
    CHECK(is_hex64(ctrl.plan_sha));
    CHECK(verify_plan(ctrl) == MmStatus::Ok);

    // Matched accounting: multimodal remaining == control remaining - projected.
    CHECK(ctrl.context_remaining == mp.context_remaining + mp.projected_tokens);
    CHECK(ctrl.plan_sha != mp.plan_sha);

    // Control does not need a projector or rights.
    ImageFixture no_proj = f;
    no_proj.proj.present = false;
    no_proj.proj.tensor_sha.clear();
    no_proj.rights = ModalityRights{};
    ModalityPlan ctrl2;
    CHECK(plan_text_only_control(no_proj.desc, no_proj.text, ctrl2) == MmStatus::Ok);
    CHECK(ctrl2.plan_sha == ctrl.plan_sha);
    ModalityPlan missing_plan;
    CHECK(plan_multimodal(no_proj.desc, no_proj.proj, no_proj.text, no_proj.tiles,
                          no_proj.rights, no_proj.policy, missing_plan) ==
          MmStatus::MissingProjector);

    // Control still fails closed on context overrun.
    TextModelInfo tight = f.text;
    tight.text_tokens = 121;
    ModalityPlan over;
    CHECK(plan_text_only_control(f.desc, tight, over) == MmStatus::ContextOverrun);
    CHECK(!over.allowed && over.reason == "RED:context-overrun");

    // Receipt for control.
    MultimodalReceipt rc;
    CHECK(emit_plan_receipt(ctrl, rc) == MmStatus::Ok);
    CHECK(rc.text_only_control && rc.allowed && rc.projected_tokens == 0u);
    CHECK(is_hex64(rc.receipt_sha));
    MultimodalReceipt rm;
    CHECK(emit_plan_receipt(mp, rm) == MmStatus::Ok);
    CHECK(rc.receipt_sha != rm.receipt_sha);
}

void test_linear_projection() {
    // Synthetic linear projector with known weights.
    ProjectorSpec spec;
    spec.present = true;
    spec.architecture = ProjectorArchitecture::Linear;
    spec.weight_type = ProjectorTensorType::F32;
    spec.in_dim = 3;
    spec.out_dim = 2;
    spec.has_bias = true;
    CHECK(bind_projector_spec(spec) == MmStatus::Ok);

    ProjectionWeights w;
    w.spec = spec;
    w.w1 = {1.0f, 2.0f, 3.0f,
            4.0f, -1.0f, 0.5f};
    w.b1 = {0.5f, -0.25f};
    CHECK(bind_projection_weights(w) == MmStatus::Ok);
    CHECK(is_hex64(w.sha256));
    CHECK(w.sha256 == projection_weights_sha(w));
    CHECK(validate_projection_weights(w) == MmStatus::Ok);

    const std::vector<float> input = {
        1.0f, 0.0f, -1.0f,
        0.5f, 2.0f, -1.0f};
    ProjectionGuard guard;
    std::vector<float> out;
    ProjectionReport rep;
    CHECK(project_tokens(w, input.data(), 2, guard, out, &rep) == MmStatus::Ok);
    CHECK(rep.status == MmStatus::Ok && rep.all_finite);
    CHECK(rep.n_tokens == 2u && rep.in_dim == 3u && rep.out_dim == 2u);
    CHECK(rep.weights_sha == w.sha256);
    CHECK(rep.output_sha == projection_output_sha(out));
    CHECK(is_hex64(rep.output_sha));
    CHECK(out.size() == 4u);
    CHECK(approx(out[0], -1.5));
    CHECK(approx(out[1], 3.25));
    CHECK(approx(out[2], 2.0));
    CHECK(approx(out[3], -0.75));

    // Determinism: repeated call yields bit-identical output and SHA.
    std::vector<float> out2;
    ProjectionReport rep2;
    CHECK(project_tokens(w, input.data(), 2, guard, out2, &rep2) == MmStatus::Ok);
    CHECK(out == out2);
    CHECK(rep.output_sha == rep2.output_sha);
    CHECK(rep.weights_sha == rep2.weights_sha);

    // Zero input returns the bias.
    const std::vector<float> zero = {0.0f, 0.0f, 0.0f};
    std::vector<float> out_zero;
    CHECK(project_tokens(w, zero.data(), 1, guard, out_zero, nullptr) == MmStatus::Ok);
    CHECK(approx(out_zero[0], 0.5));
    CHECK(approx(out_zero[1], -0.25));

    // Bias-free linearity properties: f(0)=0, f(2x)=2f(x), f(x+y)=f(x)+f(y).
    ProjectionWeights nb;
    nb.spec = spec;
    nb.spec.has_bias = false;
    CHECK(bind_projector_spec(nb.spec) == MmStatus::Ok);
    nb.w1 = w.w1;
    CHECK(bind_projection_weights(nb) == MmStatus::Ok);

    const std::vector<float> x = {1.0f, 0.0f, -1.0f};
    const std::vector<float> y = {0.5f, 2.0f, -1.0f};
    const float sum[3] = {x[0] + y[0], x[1] + y[1], x[2] + y[2]};
    const float scaled[3] = {2.0f * x[0], 2.0f * x[1], 2.0f * x[2]};
    std::vector<float> fx, fy, fsum, fscaled;
    CHECK(project_tokens(nb, x.data(), 1, guard, fx, nullptr) == MmStatus::Ok);
    CHECK(project_tokens(nb, y.data(), 1, guard, fy, nullptr) == MmStatus::Ok);
    CHECK(project_tokens(nb, sum, 1, guard, fsum, nullptr) == MmStatus::Ok);
    CHECK(project_tokens(nb, scaled, 1, guard, fscaled, nullptr) == MmStatus::Ok);
    for (size_t i = 0; i < fx.size(); ++i) {
        CHECK(approx(fsum[i], fx[i] + fy[i]));
        CHECK(approx(fscaled[i], 2.0 * fx[i]));
    }

    // Round-trip through an invertible 3x3 linear map and its inverse.
    ProjectorSpec s3;
    s3.present = true;
    s3.architecture = ProjectorArchitecture::Linear;
    s3.weight_type = ProjectorTensorType::F32;
    s3.in_dim = 3;
    s3.out_dim = 3;
    s3.has_bias = false;
    CHECK(bind_projector_spec(s3) == MmStatus::Ok);

    ProjectionWeights fw;
    fw.spec = s3;
    fw.w1 = {0.0f, 2.0f, 0.0f,
             0.5f, 0.0f, 0.0f,
             0.0f, 0.0f, 4.0f};
    CHECK(bind_projection_weights(fw) == MmStatus::Ok);

    ProjectionWeights inv;
    inv.spec = s3;
    inv.w1 = {0.0f, 2.0f, 0.0f,
              0.5f, 0.0f, 0.0f,
              0.0f, 0.0f, 0.25f};
    CHECK(bind_projection_weights(inv) == MmStatus::Ok);

    const std::vector<float> rt_in = {1.5f, -2.0f, 0.25f,
                                      0.1f, 0.2f, 0.3f};
    std::vector<float> mid, back;
    CHECK(project_tokens(fw, rt_in.data(), 2, guard, mid, nullptr) == MmStatus::Ok);
    CHECK(project_tokens(inv, mid.data(), 2, guard, back, nullptr) == MmStatus::Ok);
    CHECK(back.size() == rt_in.size());
    for (size_t i = 0; i < rt_in.size(); ++i) {
        CHECK(approx(back[i], rt_in[i]));
    }
}

void test_mlp_projection_and_guards() {
    ProjectorSpec spec;
    spec.present = true;
    spec.architecture = ProjectorArchitecture::Mlp;
    spec.weight_type = ProjectorTensorType::F32;
    spec.in_dim = 4;
    spec.out_dim = 3;
    spec.mlp_hidden = 5;
    spec.has_bias = true;
    CHECK(bind_projector_spec(spec) == MmStatus::Ok);

    ProjectionWeights w;
    w.spec = spec;
    w.w1.resize(5 * 4);
    w.b1.resize(5);
    w.w2.resize(3 * 5);
    w.b2.resize(3);
    for (uint32_t j = 0; j < 5; ++j) {
        w.b1[j] = 0.1f * static_cast<float>(j);
        for (uint32_t i = 0; i < 4; ++i) {
            w.w1[static_cast<size_t>(j) * 4 + i] =
                    static_cast<float>(0.05 * (j + 1) + 0.01 * i -
                                       0.02 * static_cast<double>((j * i) % 3));
        }
    }
    for (uint32_t o = 0; o < 3; ++o) {
        w.b2[o] = 0.05f * static_cast<float>(o + 1);
        for (uint32_t j = 0; j < 5; ++j) {
            w.w2[static_cast<size_t>(o) * 5 + j] =
                    static_cast<float>(0.1 * ((o + 1) * (j + 1) % 5) - 0.15);
        }
    }
    CHECK(bind_projection_weights(w) == MmStatus::Ok);

    const std::vector<float> input = {
        0.2f, -0.4f, 0.6f, 0.8f,
        -1.0f, 0.5f, 0.25f, -0.75f};
    ProjectionGuard guard;
    std::vector<float> out;
    ProjectionReport rep;
    CHECK(project_tokens(w, input.data(), 2, guard, out, &rep) == MmStatus::Ok);
    CHECK(rep.status == MmStatus::Ok && rep.all_finite);
    CHECK(out.size() == 6u);
    CHECK(rep.output_sha == projection_output_sha(out));

    // Independent double-precision reference for the tanh MLP.
    for (uint32_t t = 0; t < 2; ++t) {
        double h[5];
        for (uint32_t j = 0; j < 5; ++j) {
            double acc = w.b1[j];
            for (uint32_t i = 0; i < 4; ++i) {
                acc += static_cast<double>(w.w1[static_cast<size_t>(j) * 4 + i]) *
                       static_cast<double>(input[static_cast<size_t>(t) * 4 + i]);
            }
            h[j] = std::tanh(acc);
        }
        for (uint32_t o = 0; o < 3; ++o) {
            double acc = w.b2[o];
            for (uint32_t j = 0; j < 5; ++j) {
                acc += static_cast<double>(w.w2[static_cast<size_t>(o) * 5 + j]) * h[j];
            }
            CHECK(approx(out[static_cast<size_t>(t) * 3 + o], acc));
        }
    }

    // Deterministic repeat.
    std::vector<float> out2;
    CHECK(project_tokens(w, input.data(), 2, guard, out2, nullptr) == MmStatus::Ok);
    CHECK(out == out2);

    // Zero input: h = tanh(b1), y = b2 + W2 h.
    const std::vector<float> zero(4, 0.0f);
    std::vector<float> out_z;
    CHECK(project_tokens(w, zero.data(), 1, guard, out_z, nullptr) == MmStatus::Ok);
    for (uint32_t o = 0; o < 3; ++o) {
        double acc = w.b2[o];
        for (uint32_t j = 0; j < 5; ++j) {
            acc += static_cast<double>(w.w2[static_cast<size_t>(o) * 5 + j]) *
                   std::tanh(static_cast<double>(w.b1[j]));
        }
        CHECK(approx(out_z[o], acc));
    }

    // Shape / finiteness / tamper guards.
    {
        ProjectionWeights bad = w;
        bad.w1.pop_back();
        bad.sha256.clear();
        std::vector<float> o;
        ProjectionReport r;
        CHECK(project_tokens(bad, input.data(), 2, guard, o, &r) ==
              MmStatus::ShapeMismatch);
        CHECK(o.empty() && r.status == MmStatus::ShapeMismatch);
    }
    {
        ProjectionWeights bad = w;
        bad.w1[0] = std::numeric_limits<float>::quiet_NaN();
        bad.sha256.clear();
        std::vector<float> o;
        CHECK(project_tokens(bad, input.data(), 2, guard, o, nullptr) ==
              MmStatus::NonFinite);
        CHECK(o.empty());
    }
    {
        std::vector<float> bad_in = input;
        bad_in[1] = std::numeric_limits<float>::infinity();
        std::vector<float> o;
        ProjectionReport r;
        CHECK(project_tokens(w, bad_in.data(), 2, guard, o, &r) ==
              MmStatus::NonFinite);
        CHECK(o.empty() && r.status == MmStatus::NonFinite && !r.all_finite);
    }
    {
        ProjectionWeights bad = w;
        bad.w1[0] = 0.5f; // valid finite mutation, stale sha256
        std::vector<float> o;
        CHECK(project_tokens(bad, input.data(), 2, guard, o, nullptr) ==
              MmStatus::TamperDetected);
        CHECK(o.empty());
    }
    {
        ProjectionGuard g = guard;
        g.max_weight_abs = 0.01;
        std::vector<float> o;
        CHECK(project_tokens(w, input.data(), 2, g, o, nullptr) ==
              MmStatus::NormOutOfRange);
        CHECK(o.empty());
    }
    {
        ProjectionGuard g = guard;
        g.max_input_l2_norm = 0.1;
        std::vector<float> o;
        CHECK(project_tokens(w, input.data(), 2, g, o, nullptr) ==
              MmStatus::NormOutOfRange);
    }
    {
        ProjectionGuard g = guard;
        g.max_output_abs = 1e-9;
        std::vector<float> o;
        CHECK(project_tokens(w, input.data(), 2, g, o, nullptr) ==
              MmStatus::NormOutOfRange);
    }
    {
        ProjectionGuard g = guard;
        g.max_output_l2_norm = 1e-9;
        std::vector<float> o;
        CHECK(project_tokens(w, input.data(), 2, g, o, nullptr) ==
              MmStatus::NormOutOfRange);
    }
    {
        ProjectionGuard g = guard;
        g.max_weight_abs = -1.0;
        std::vector<float> o;
        CHECK(project_tokens(w, input.data(), 2, g, o, nullptr) ==
              MmStatus::InvalidArgument);
    }

    // Non-finite output overflow: float cast overflows to +inf.
    {
        ProjectorSpec s1;
        s1.present = true;
        s1.architecture = ProjectorArchitecture::Linear;
        s1.weight_type = ProjectorTensorType::F32;
        s1.in_dim = 1;
        s1.out_dim = 1;
        s1.has_bias = false;
        CHECK(bind_projector_spec(s1) == MmStatus::Ok);
        ProjectionWeights ow;
        ow.spec = s1;
        ow.w1 = {1e38f};
        std::vector<float> o;
        ProjectionGuard g;
        g.check_norm_scale = false;
        const float big[1] = {1e38f};
        ProjectionReport r;
        CHECK(project_tokens(ow, big, 1, g, o, &r) == MmStatus::NonFinite);
        CHECK(o.empty() && !r.all_finite);
    }

    // Missing projector weights.
    {
        ProjectionWeights missing;
        std::vector<float> o;
        CHECK(project_tokens(missing, input.data(), 2, guard, o, nullptr) ==
              MmStatus::MissingProjector);
    }

    // Null / empty input.
    {
        std::vector<float> o;
        CHECK(project_tokens(w, nullptr, 2, guard, o, nullptr) ==
              MmStatus::InvalidArgument);
        CHECK(project_tokens(w, input.data(), 0, guard, o, nullptr) ==
              MmStatus::InvalidArgument);
    }
}

void test_tamper_and_receipts() {
    ImageFixture f = make_image_fixture();
    ModalityPlan p;
    CHECK(plan_multimodal(f.desc, f.proj, f.text, f.tiles, f.rights, f.policy, p) ==
          MmStatus::Ok);

    // Expected projector digest gate.
    ModalityPlan mismatch;
    CHECK(plan_multimodal(f.desc, f.proj, f.text, f.tiles, f.rights, f.policy,
                          mismatch, std::string(64, '0')) ==
          MmStatus::TamperDetected);
    CHECK(mismatch.reason == "RED:tamper-detected");
    CHECK(!mismatch.allowed && mismatch.projected_tokens == 0u);

    ModalityPlan match;
    CHECK(plan_multimodal(f.desc, f.proj, f.text, f.tiles, f.rights, f.policy,
                          match, p.projector_sha) == MmStatus::Ok);
    CHECK(match.plan_sha == p.plan_sha);

    // Tampered projector tensor_sha.
    {
        ImageFixture g = f;
        g.proj.tensor_sha = std::string(64, '0');
        ModalityPlan q;
        CHECK(plan_multimodal(g.desc, g.proj, g.text, g.tiles, g.rights, g.policy, q) ==
              MmStatus::TamperDetected);
        CHECK(validate_projector_spec(g.proj) == MmStatus::TamperDetected);
    }

    // Tampered plan fields invalidate plan_sha.
    {
        ModalityPlan tampered = p;
        tampered.projected_tokens += 1u;
        CHECK(verify_plan(tampered) == MmStatus::TamperDetected);
        MultimodalReceipt r;
        CHECK(emit_plan_receipt(tampered, r) == MmStatus::TamperDetected);
        CHECK(r.status == MmStatus::TamperDetected);
        CHECK(r.reason == "RED:tamper-detected");
        CHECK(!r.allowed);
        CHECK(is_hex64(r.receipt_sha));
        CHECK(r.plan_sha == p.plan_sha);
    }
    {
        ModalityPlan tampered = p;
        tampered.tiles[1].x += 1u;
        CHECK(verify_plan(tampered) == MmStatus::TamperDetected);
    }
    {
        ModalityPlan tampered = p;
        tampered.reason = "OK ";
        CHECK(verify_plan(tampered) == MmStatus::TamperDetected);
    }

    // Normal receipt sealing and canonical JSON.
    MultimodalReceipt r1, r2;
    CHECK(emit_plan_receipt(p, r1) == MmStatus::Ok);
    CHECK(emit_plan_receipt(p, r2) == MmStatus::Ok);
    CHECK(r1.status == MmStatus::Ok && r1.reason == "OK");
    CHECK(r1.allowed && !r1.text_only_control);
    CHECK(r1.modality == Modality::Image);
    CHECK(r1.raw_tokens == 16u && r1.projected_tokens == 4u);
    CHECK(r1.text_tokens == 10u && r1.reserve_tokens == 8u);
    CHECK(r1.n_ctx == 128u && r1.context_remaining == 106u);
    CHECK(r1.token_budget == 8u && r1.tile_count == 4u);
    CHECK(r1.gate_mask == 255u);
    CHECK(r1.projector_sha == p.projector_sha);
    CHECK(r1.plan_sha == p.plan_sha);
    CHECK(is_hex64(r1.receipt_sha));
    CHECK(r1.receipt_sha == r2.receipt_sha);
    const std::string json = receipt_canonical_json(r1);
    CHECK(json.find("\"schema\":\"cyber.multimodal_bridge.receipt.v1\"") !=
          std::string::npos);
    CHECK(json.find("\"receipt_sha\":\"") != std::string::npos);
    CHECK(json.find(r1.receipt_sha) != std::string::npos);
    CHECK(json.find("\"plan_sha\":\"") != std::string::npos);

    // Different valid plan -> different plan digest and receipt.
    {
        ImageFixture g = f;
        g.desc.token_budget = 0;
        g.text.n_ctx = 256;
        ModalityPlan q;
        CHECK(plan_multimodal(g.desc, g.proj, g.text, g.tiles, g.rights, g.policy, q) ==
              MmStatus::Ok);
        CHECK(q.plan_sha != p.plan_sha);
        MultimodalReceipt rq;
        CHECK(emit_plan_receipt(q, rq) == MmStatus::Ok);
        CHECK(rq.receipt_sha != r1.receipt_sha);
    }

    // Failed plan receipt still seals with its typed NODATA reason.
    {
        ImageFixture g = f;
        g.proj.present = false;
        g.proj.tensor_sha.clear();
        ModalityPlan q;
        CHECK(plan_multimodal(g.desc, g.proj, g.text, g.tiles, g.rights, g.policy, q) ==
              MmStatus::MissingProjector);
        MultimodalReceipt rq;
        CHECK(emit_plan_receipt(q, rq) == MmStatus::MissingProjector);
        CHECK(rq.status == MmStatus::MissingProjector);
        CHECK(rq.reason == "NODATA:missing-projector");
        CHECK(!rq.allowed && is_hex64(rq.receipt_sha));
        CHECK(rq.receipt_sha != r1.receipt_sha);
    }
}

} // namespace

int main() {
    test_vocab_and_digests();
    test_valid_plans_and_tiles();
    test_rejections();
    test_control_plan();
    test_linear_projection();
    test_mlp_projection_and_guards();
    test_tamper_and_receipts();

    std::printf("\n%d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
