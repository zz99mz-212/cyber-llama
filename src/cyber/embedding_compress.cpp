// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module embedding_compress; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// cyber-llama deterministic embedding compression prototype (clean-room, R180).
// Classical scalar CPU arithmetic only. No quantum claim. Test data is synthetic.

#include "cyber_llama/embedding_compress.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace embedding_compress {

static_assert(sizeof(float) == 4, "embedding_compress requires 32-bit float");
static_assert(sizeof(uint32_t) == 4, "embedding_compress requires 32-bit uint32_t");

namespace {

constexpr uint64_t kHardMaxFitOps = 1ull << 28;

const uint8_t kMagicBytes[4] = {'C', 'Y', 'E', 'C'};

Status fail(Status status, std::string * reason) {
    if (reason != nullptr) {
        *reason = status_token(status);
    }
    return status;
}

Status fail_with(Status status, const char * detail, std::string * reason) {
    if (reason != nullptr) {
        *reason = std::string(status_token(status)) + ":" + detail;
    }
    return status;
}

bool add_overflow_u64(uint64_t a, uint64_t b, uint64_t * out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) return true;
    *out = a + b;
    return false;
}

bool mul_overflow_u64(uint64_t a, uint64_t b, uint64_t * out) noexcept {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return true;
    *out = a * b;
    return false;
}

bool valid_method(Method method) noexcept {
    return method == Method::JensenLindenstraussDense ||
           method == Method::JensenLindenstraussSparse || method == Method::PcaSvd;
}

bool valid_quant(QuantMode quant) noexcept {
    return quant == QuantMode::None || quant == QuantMode::Int8PerDim ||
           quant == QuantMode::Product;
}

bool valid_dims(uint32_t input_dim, uint32_t output_dim) noexcept {
    return input_dim > 0u && input_dim <= kHardMaxDim && output_dim > 0u &&
           output_dim <= kHardMaxOutDim && output_dim <= input_dim;
}

struct Rng {
    uint64_t state = 0;

    explicit Rng(uint64_t seed) noexcept : state(seed) {}

    uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    }

    double uniform() noexcept {
        return static_cast<double>(next() >> 11u) *
               (1.0 / 9007199254740992.0);
    }
};

bool all_finite(const float * data, size_t count) noexcept {
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(data[i])) return false;
    }
    return true;
}

bool all_finite_vec(const std::vector<float> & data) noexcept {
    return all_finite(data.data(), data.size());
}

double cosine_raw(const float * a, const float * b, size_t dim) noexcept {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        const double x = static_cast<double>(a[i]);
        const double y = static_cast<double>(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    const double den = std::sqrt(na * nb);
    if (!(den > 1e-30) || !std::isfinite(den)) return 0.0;
    return dot / den;
}

double l2_sq_raw(const float * a, const float * b, size_t dim) noexcept {
    double sum = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum += d * d;
    }
    return sum;
}

Status validate_data_matrix(const float * data, size_t count, uint32_t dim,
                            std::string * reason) {
    if (count == 0u) return fail(Status::NoDataEmpty, reason);
    if (data == nullptr) return fail(Status::NoDataNullBuffer, reason);
    uint64_t elements = 0;
    if (mul_overflow_u64(static_cast<uint64_t>(count), dim, &elements) ||
        elements > kHardMaxElements) {
        return fail(Status::NoDataShapeOverflow, reason);
    }
    if (!all_finite(data, static_cast<size_t>(elements))) {
        return fail(Status::NoDataNonFinite, reason);
    }
    return Status::Ok;
}

uint64_t required_matrix_ops(uint64_t a, uint64_t b, uint64_t c) noexcept {
    uint64_t ab = 0;
    uint64_t abc = 0;
    if (mul_overflow_u64(a, b, &ab) || mul_overflow_u64(ab, c, &abc)) {
        return std::numeric_limits<uint64_t>::max();
    }
    return abc;
}

// ---------------------------------------------------------------------------
// Compute projection matrix (deterministic seeded)
// ---------------------------------------------------------------------------

void generate_dense_jl(uint32_t output_dim, uint32_t input_dim, uint32_t seed,
                       std::vector<float> * matrix) {
    matrix->assign(static_cast<size_t>(output_dim) * input_dim, 0.0f);
    Rng rng(static_cast<uint64_t>(seed) ^ 0xD1B54A32D192ED03ull);
    const float scale =
        static_cast<float>(1.0 / std::sqrt(static_cast<double>(output_dim)));
    for (size_t i = 0; i < matrix->size(); ++i) {
        const bool neg = (rng.next() >> 63u) != 0u;
        (*matrix)[i] = neg ? -scale : scale;
    }
}

void generate_sparse_jl(uint32_t output_dim, uint32_t input_dim, uint32_t density,
                        uint32_t seed, std::vector<float> * matrix) {
    matrix->assign(static_cast<size_t>(output_dim) * input_dim, 0.0f);
    Rng rng(static_cast<uint64_t>(seed) ^ 0xA24BAED4963EE407ull);
    const float scale =
        static_cast<float>(1.0 / std::sqrt(static_cast<double>(density)));
    std::vector<uint32_t> rows;
    rows.reserve(density);
    for (uint32_t c = 0; c < input_dim; ++c) {
        rows.clear();
        while (rows.size() < density) {
            const uint32_t r = static_cast<uint32_t>(rng.next() % output_dim);
            bool duplicate = false;
            for (uint32_t existing : rows) {
                if (existing == r) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) rows.push_back(r);
        }
        for (uint32_t r : rows) {
            const bool neg = (rng.next() >> 63u) != 0u;
            (*matrix)[static_cast<size_t>(r) * input_dim + c] =
                neg ? -scale : scale;
        }
    }
}

// Deterministic bounded cyclic Jacobi eigendecomposition of a real symmetric
// matrix. Writes eigenvalues diag(A) and eigenvectors as columns of V.
void jacobi_symmetric(std::vector<double> * a, uint32_t n, uint32_t max_sweeps,
                      std::vector<double> * v) {
    v->assign(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t i = 0; i < n; ++i) (*v)[static_cast<size_t>(i) * n + i] = 1.0;

    for (uint32_t sweep = 0; sweep < max_sweeps; ++sweep) {
        double max_diag = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            max_diag = std::max(max_diag,
                                std::fabs((*a)[static_cast<size_t>(i) * n + i]));
        }
        const double tol = 1e-13 * std::max(1.0, max_diag);
        double max_off = 0.0;
        for (uint32_t p = 0; p < n; ++p) {
            for (uint32_t q = p + 1u; q < n; ++q) {
                const size_t pnq = static_cast<size_t>(p) * n + q;
                const double apq = (*a)[pnq];
                max_off = std::max(max_off, std::fabs(apq));
                if (std::fabs(apq) <= tol) continue;
                const size_t pnp = static_cast<size_t>(p) * n + p;
                const size_t qnq = static_cast<size_t>(q) * n + q;
                const double app = (*a)[pnp];
                const double aqq = (*a)[qnq];
                const double tau = (aqq - app) / (2.0 * apq);
                const double sign = (tau >= 0.0) ? 1.0 : -1.0;
                const double t =
                    sign / (std::fabs(tau) + std::sqrt(1.0 + tau * tau));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                for (uint32_t k = 0; k < n; ++k) {
                    if (k == p || k == q) continue;
                    const size_t knp = static_cast<size_t>(k) * n + p;
                    const size_t knq = static_cast<size_t>(k) * n + q;
                    const double akp = (*a)[knp];
                    const double akq = (*a)[knq];
                    const double nkp = c * akp - s * akq;
                    const double nkq = s * akp + c * akq;
                    (*a)[knp] = nkp;
                    (*a)[static_cast<size_t>(p) * n + k] = nkp;
                    (*a)[knq] = nkq;
                    (*a)[static_cast<size_t>(q) * n + k] = nkq;
                }
                (*a)[pnp] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                (*a)[qnq] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                (*a)[pnq] = 0.0;
                (*a)[static_cast<size_t>(q) * n + p] = 0.0;
                for (uint32_t i = 0; i < n; ++i) {
                    const size_t inp = static_cast<size_t>(i) * n + p;
                    const size_t inq = static_cast<size_t>(i) * n + q;
                    const double vip = (*v)[inp];
                    const double viq = (*v)[inq];
                    (*v)[inp] = c * vip - s * viq;
                    (*v)[inq] = s * vip + c * viq;
                }
            }
        }
        if (max_off <= tol) break;
    }
}

Status fit_pca(const float * data, size_t count, const Config & config,
               Params * params, std::string * reason) {
    const uint32_t d = config.input_dim;
    const uint32_t k = config.output_dim;
    uint64_t cov_ops = required_matrix_ops(count, d, d);
    uint64_t jacobi_ops = required_matrix_ops(d, d, d);
    uint64_t jacobi_total = 0;
    if (cov_ops > kHardMaxFitOps ||
        mul_overflow_u64(jacobi_ops, config.pca_max_sweeps, &jacobi_total) ||
        jacobi_total > kHardMaxFitOps) {
        return fail(Status::NoDataShapeOverflow, reason);
    }

    std::vector<double> mean(d, 0.0);
    for (size_t i = 0; i < count; ++i) {
        const float * row = data + i * d;
        for (uint32_t j = 0; j < d; ++j) mean[j] += row[j];
    }
    for (uint32_t j = 0; j < d; ++j) mean[j] /= static_cast<double>(count);

    std::vector<double> cov(static_cast<size_t>(d) * d, 0.0);
    std::vector<double> diff(d, 0.0);
    for (size_t i = 0; i < count; ++i) {
        const float * row = data + i * d;
        for (uint32_t j = 0; j < d; ++j) {
            diff[j] = static_cast<double>(row[j]) - mean[j];
        }
        for (uint32_t a = 0; a < d; ++a) {
            for (uint32_t b = a; b < d; ++b) {
                const double value = diff[a] * diff[b];
                cov[static_cast<size_t>(a) * d + b] += value;
                if (a != b) cov[static_cast<size_t>(b) * d + a] += value;
            }
        }
    }
    const double inv = 1.0 / static_cast<double>(count);
    for (double & value : cov) value *= inv;

    std::vector<double> vectors;
    jacobi_symmetric(&cov, d, config.pca_max_sweeps, &vectors);

    std::vector<std::pair<double, uint32_t>> eigen;
    eigen.reserve(d);
    for (uint32_t i = 0; i < d; ++i) {
        const double value = cov[static_cast<size_t>(i) * d + i];
        if (!std::isfinite(value)) {
            return fail(Status::NoDataNonFinite, reason);
        }
        eigen.emplace_back(value, i);
    }
    std::stable_sort(eigen.begin(), eigen.end(),
                     [](const std::pair<double, uint32_t> & lhs,
                        const std::pair<double, uint32_t> & rhs) {
                         if (lhs.first != rhs.first) return lhs.first > rhs.first;
                         return lhs.second < rhs.second;
                     });

    params->center.resize(d);
    for (uint32_t j = 0; j < d; ++j) {
        params->center[j] = static_cast<float>(mean[j]);
        if (!std::isfinite(params->center[j])) {
            return fail(Status::NoDataNonFinite, reason);
        }
    }
    params->matrix.assign(static_cast<size_t>(k) * d, 0.0f);
    std::vector<double> column(d, 0.0);
    for (uint32_t r = 0; r < k; ++r) {
        const uint32_t column_index = eigen[r].second;
        uint32_t max_idx = 0;
        double max_abs = -1.0;
        for (uint32_t i = 0; i < d; ++i) {
            column[i] = vectors[static_cast<size_t>(i) * d + column_index];
            if (std::fabs(column[i]) > max_abs) {
                max_abs = std::fabs(column[i]);
                max_idx = i;
            }
        }
        // Canonical sign: largest-magnitude component is non-negative.
        if (column[max_idx] < 0.0) {
            for (double & value : column) value = -value;
        }
        for (uint32_t i = 0; i < d; ++i) {
            const float value = static_cast<float>(column[i]);
            if (!std::isfinite(value)) {
                return fail(Status::NoDataNonFinite, reason);
            }
            params->matrix[static_cast<size_t>(r) * d + i] = value;
        }
    }
    return Status::Ok;
}

void project_one(const Params & params, const float * input,
                 std::vector<float> * out) {
    const uint32_t d = params.input_dim;
    const uint32_t k = params.output_dim;
    const bool has_center = !params.center.empty();
    out->resize(k);
    for (uint32_t r = 0; r < k; ++r) {
        const float * row = params.matrix.data() + static_cast<size_t>(r) * d;
        double sum = 0.0;
        if (has_center) {
            for (uint32_t i = 0; i < d; ++i) {
                sum += static_cast<double>(row[i]) *
                       (static_cast<double>(input[i]) -
                        static_cast<double>(params.center[i]));
            }
        } else {
            for (uint32_t i = 0; i < d; ++i) {
                sum += static_cast<double>(row[i]) *
                       static_cast<double>(input[i]);
            }
        }
        (*out)[r] = static_cast<float>(sum);
    }
}

Status fit_quantization(const float * data, size_t count, const Config & config,
                        Params * params, std::string * reason) {
    if (config.quant == QuantMode::None) return Status::Ok;

    const uint32_t d = config.input_dim;
    const uint32_t k = config.output_dim;
    uint64_t proj_ops = required_matrix_ops(count, k, d);
    if (proj_ops > kHardMaxFitOps) {
        return fail(Status::NoDataShapeOverflow, reason);
    }
    std::vector<float> projected(static_cast<size_t>(count) * k, 0.0f);
    std::vector<float> temp;
    for (size_t i = 0; i < count; ++i) {
        project_one(*params, data + i * d, &temp);
        for (uint32_t j = 0; j < k; ++j) {
            if (!std::isfinite(temp[j])) {
                return fail(Status::NoDataNonFinite, reason);
            }
            projected[i * k + j] = temp[j];
        }
    }

    if (config.quant == QuantMode::Int8PerDim) {
        params->quant_scales.assign(k, 1.0f);
        for (uint32_t j = 0; j < k; ++j) {
            double max_abs = 0.0;
            for (size_t i = 0; i < count; ++i) {
                max_abs = std::max(
                    max_abs,
                    std::fabs(static_cast<double>(projected[i * k + j])));
            }
            const float scale =
                max_abs > 0.0 ? static_cast<float>(max_abs / 127.0) : 1.0f;
            if (!std::isfinite(scale) || !(scale > 0.0f)) {
                return fail(Status::NoDataNonFinite, reason);
            }
            params->quant_scales[j] = scale;
        }
        return Status::Ok;
    }

    // Product quantization: deterministic Lloyd k-means per subspace.
    const uint32_t sub_dim = config.pq_sub_dim;
    const uint32_t bits = config.pq_bits;
    const uint32_t codebook_size = 1u << bits;
    if (count < codebook_size) {
        return fail(Status::NoDataInsufficientSamples, reason);
    }
    const uint32_t subspaces = k / sub_dim;
    params->pq_sub_dim = sub_dim;
    params->pq_bits = bits;
    params->pq_iterations = config.pq_iterations;
    params->pq_num_subspaces = subspaces;
    params->pq_codebook_size = codebook_size;
    params->pq_codebooks.assign(
        static_cast<size_t>(subspaces) * codebook_size * sub_dim, 0.0f);

    std::vector<uint32_t> chosen;
    chosen.reserve(codebook_size);
    std::vector<uint32_t> assignment(count, std::numeric_limits<uint32_t>::max());
    std::vector<double> accum(static_cast<size_t>(codebook_size) * sub_dim, 0.0);
    std::vector<uint32_t> counts(codebook_size, 0u);

    for (uint32_t s = 0; s < subspaces; ++s) {
        const uint32_t offset = s * sub_dim;
        float * codebook = params->pq_codebooks.data() +
                           static_cast<size_t>(s) * codebook_size * sub_dim;
        Rng rng(static_cast<uint64_t>(config.seed) ^
                (0x9E3779B97F4A7C15ull * static_cast<uint64_t>(s + 1u)));
        chosen.clear();
        while (chosen.size() < codebook_size) {
            const uint32_t idx = static_cast<uint32_t>(rng.next() % count);
            bool duplicate = false;
            for (uint32_t existing : chosen) {
                if (existing == idx) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) chosen.push_back(idx);
        }
        for (uint32_t c = 0; c < codebook_size; ++c) {
            const float * source = projected.data() +
                                   static_cast<size_t>(chosen[c]) * k + offset;
            float * dest = codebook + static_cast<size_t>(c) * sub_dim;
            for (uint32_t j = 0; j < sub_dim; ++j) dest[j] = source[j];
        }
        std::fill(assignment.begin(), assignment.end(),
                  std::numeric_limits<uint32_t>::max());
        for (uint32_t iter = 0; iter < config.pq_iterations; ++iter) {
            std::fill(accum.begin(), accum.end(), 0.0);
            std::fill(counts.begin(), counts.end(), 0u);
            bool changed = false;
            for (size_t i = 0; i < count; ++i) {
                const float * point =
                    projected.data() + i * k + offset;
                uint32_t best = 0;
                double best_dist = std::numeric_limits<double>::infinity();
                for (uint32_t c = 0; c < codebook_size; ++c) {
                    const float * centroid =
                        codebook + static_cast<size_t>(c) * sub_dim;
                    double dist = 0.0;
                    for (uint32_t j = 0; j < sub_dim; ++j) {
                        const double delta = static_cast<double>(point[j]) -
                                             static_cast<double>(centroid[j]);
                        dist += delta * delta;
                    }
                    if (dist < best_dist) {
                        best_dist = dist;
                        best = c;
                    }
                }
                if (assignment[i] != best) {
                    assignment[i] = best;
                    changed = true;
                }
                ++counts[best];
                double * slot = accum.data() +
                                static_cast<size_t>(best) * sub_dim;
                for (uint32_t j = 0; j < sub_dim; ++j) {
                    slot[j] += static_cast<double>(point[j]);
                }
            }
            for (uint32_t c = 0; c < codebook_size; ++c) {
                if (counts[c] == 0u) continue;
                const double inv = 1.0 / static_cast<double>(counts[c]);
                float * centroid = codebook + static_cast<size_t>(c) * sub_dim;
                const double * slot = accum.data() +
                                      static_cast<size_t>(c) * sub_dim;
                for (uint32_t j = 0; j < sub_dim; ++j) {
                    centroid[j] = static_cast<float>(slot[j] * inv);
                    if (!std::isfinite(centroid[j])) {
                        return fail(Status::NoDataNonFinite, reason);
                    }
                }
            }
            if (!changed) break;
        }
    }
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// Serialization helpers
// ---------------------------------------------------------------------------

uint32_t crc32_bytes(const uint8_t * data, size_t size) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < size; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int k = 0; k < 8; ++k) {
            crc = (crc & 1u) != 0u ? ((crc >> 1u) ^ 0xEDB88320u) : (crc >> 1u);
        }
    }
    return ~crc;
}

void put_u16(std::vector<uint8_t> * out, uint16_t value) {
    out->push_back(static_cast<uint8_t>(value & 0xFFu));
    out->push_back(static_cast<uint8_t>((value >> 8u) & 0xFFu));
}

void put_u32(std::vector<uint8_t> * out, uint32_t value) {
    out->push_back(static_cast<uint8_t>(value & 0xFFu));
    out->push_back(static_cast<uint8_t>((value >> 8u) & 0xFFu));
    out->push_back(static_cast<uint8_t>((value >> 16u) & 0xFFu));
    out->push_back(static_cast<uint8_t>((value >> 24u) & 0xFFu));
}

void put_f32(std::vector<uint8_t> * out, float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    put_u32(out, bits);
}

uint16_t get_u16(const uint8_t * p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8u));
}

uint32_t get_u32(const uint8_t * p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

float get_f32(const uint8_t * p) noexcept {
    const uint32_t bits = get_u32(p);
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// ---------------------------------------------------------------------------
// Retrieval helpers
// ---------------------------------------------------------------------------

void top_k_indices(const float * query, const float * database,
                   size_t db_count, uint32_t dim, uint32_t k,
                   std::vector<uint32_t> * out) {
    std::vector<std::pair<double, uint32_t>> scores;
    scores.reserve(db_count);
    for (size_t i = 0; i < db_count; ++i) {
        const double score = cosine_raw(query, database + i * dim, dim);
        scores.emplace_back(score, static_cast<uint32_t>(i));
    }
    std::stable_sort(scores.begin(), scores.end(),
                     [](const std::pair<double, uint32_t> & lhs,
                        const std::pair<double, uint32_t> & rhs) {
                         if (lhs.first != rhs.first) return lhs.first > rhs.first;
                         return lhs.second < rhs.second;
                     });
    out->clear();
    out->reserve(k);
    for (uint32_t i = 0; i < k; ++i) out->push_back(scores[i].second);
}

Status compute_recall(const float * db_full, const float * query_full,
                      size_t db_count, size_t query_count, uint32_t input_dim,
                      const float * db_eval, const float * query_eval,
                      uint32_t eval_dim, uint32_t k, double * recall_out,
                      double * mean_top1_cosine_out) {
    double recall_sum = 0.0;
    double cos_sum = 0.0;
    std::vector<uint32_t> truth;
    std::vector<uint32_t> predicted;
    for (size_t q = 0; q < query_count; ++q) {
        const float * qf = query_full + q * input_dim;
        top_k_indices(qf, db_full, db_count, input_dim, k, &truth);
        const double top_cos =
            cosine_raw(qf, db_full + static_cast<size_t>(truth[0]) * input_dim,
                       input_dim);
        cos_sum += top_cos;
        const float * qe = query_eval + q * eval_dim;
        top_k_indices(qe, db_eval, db_count, eval_dim, k, &predicted);
        uint32_t hits = 0;
        for (uint32_t a : truth) {
            for (uint32_t b : predicted) {
                if (a == b) {
                    ++hits;
                    break;
                }
            }
        }
        recall_sum += static_cast<double>(hits) / static_cast<double>(k);
    }
    *recall_out = recall_sum / static_cast<double>(query_count);
    if (mean_top1_cosine_out != nullptr) {
        *mean_top1_cosine_out = cos_sum / static_cast<double>(query_count);
    }
    return Status::Ok;
}

Status collect_transforms(const Compressor & compressor, const float * data,
                          size_t count, std::vector<float> * out,
                          std::string * reason) {
    const Params & params = compressor.params;
    const uint32_t dim = params.input_dim;
    const uint32_t out_dim = params.output_dim;
    out->assign(static_cast<size_t>(count) * out_dim, 0.0f);
    std::vector<float> one;
    for (size_t i = 0; i < count; ++i) {
        const Status status =
            transform(compressor, data + i * dim, &one, reason);
        if (status != Status::Ok) return status;
        std::copy(one.begin(), one.end(),
                  out->begin() + static_cast<size_t>(i) * out_dim);
    }
    return Status::Ok;
}

Status reduce_matrix(const Compressor & compressor, const float * data,
                     size_t count, std::vector<float> * out,
                     std::string * reason) {
    const uint32_t dim = compressor.params.input_dim;
    const uint32_t out_dim = compressor.params.output_dim;
    out->assign(static_cast<size_t>(count) * out_dim, 0.0f);
    CompressedVector compressed;
    std::vector<float> reduced;
    for (size_t i = 0; i < count; ++i) {
        Status status = compress(compressor, data + i * dim, &compressed, reason);
        if (status != Status::Ok) return status;
        status = decompress(compressor, compressed, &reduced, reason);
        if (status != Status::Ok) return status;
        for (uint32_t j = 0; j < out_dim; ++j) {
            (*out)[i * out_dim + j] = reduced[j];
        }
    }
    return Status::Ok;
}

} // namespace

// ---------------------------------------------------------------------------
// Public tokens
// ---------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "synthetic-prototype-no-quantum-claim";
}

const char * status_name(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "Ok";
    case Status::RedBoundMissed: return "RedBoundMissed";
    case Status::RedRetrievalDegraded: return "RedRetrievalDegraded";
    case Status::NoDataEmpty: return "NoDataEmpty";
    case Status::NoDataInvalidShape: return "NoDataInvalidShape";
    case Status::NoDataShapeOverflow: return "NoDataShapeOverflow";
    case Status::NoDataNonFinite: return "NoDataNonFinite";
    case Status::NoDataInvalidConfig: return "NoDataInvalidConfig";
    case Status::NoDataNullBuffer: return "NoDataNullBuffer";
    case Status::NoDataInsufficientSamples: return "NoDataInsufficientSamples";
    case Status::NoDataNotFitted: return "NoDataNotFitted";
    case Status::NoDataInvalidHeader: return "NoDataInvalidHeader";
    case Status::NoDataChecksumMismatch: return "NoDataChecksumMismatch";
    case Status::NoDataTruncated: return "NoDataTruncated";
    case Status::NoDataTrailingData: return "NoDataTrailingData";
    case Status::NoDataOverflow: return "NoDataOverflow";
    case Status::NoDataZeroVector: return "NoDataZeroVector";
    case Status::NoDataInvalidMetric: return "NoDataInvalidMetric";
    }
    return "NoDataInvalidConfig";
}

const char * status_token(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "OK";
    case Status::RedBoundMissed: return "RED:distortion-bound-missed";
    case Status::RedRetrievalDegraded: return "RED:retrieval-degraded";
    case Status::NoDataEmpty: return "NODATA:empty";
    case Status::NoDataInvalidShape: return "NODATA:invalid-shape";
    case Status::NoDataShapeOverflow: return "NODATA:shape-overflow";
    case Status::NoDataNonFinite: return "NODATA:nonfinite";
    case Status::NoDataInvalidConfig: return "NODATA:invalid-config";
    case Status::NoDataNullBuffer: return "NODATA:null-buffer";
    case Status::NoDataInsufficientSamples: return "NODATA:insufficient-samples";
    case Status::NoDataNotFitted: return "NODATA:not-fitted";
    case Status::NoDataInvalidHeader: return "NODATA:invalid-header";
    case Status::NoDataChecksumMismatch: return "NODATA:checksum-mismatch";
    case Status::NoDataTruncated: return "NODATA:truncated";
    case Status::NoDataTrailingData: return "NODATA:trailing-data";
    case Status::NoDataOverflow: return "NODATA:overflow";
    case Status::NoDataZeroVector: return "NODATA:zero-vector";
    case Status::NoDataInvalidMetric: return "NODATA:invalid-metric";
    }
    return "NODATA:invalid-config";
}

bool status_is_ok(Status status) noexcept { return status == Status::Ok; }
bool status_is_red(Status status) noexcept {
    return status == Status::RedBoundMissed ||
           status == Status::RedRetrievalDegraded;
}
bool status_is_nodata(Status status) noexcept {
    return static_cast<int32_t>(status) < 0;
}

const char * method_name(Method method) noexcept {
    switch (method) {
    case Method::JensenLindenstraussDense: return "jl-dense";
    case Method::JensenLindenstraussSparse: return "jl-sparse";
    case Method::PcaSvd: return "pca-svd";
    }
    return "invalid";
}

const char * quant_name(QuantMode quant) noexcept {
    switch (quant) {
    case QuantMode::None: return "none";
    case QuantMode::Int8PerDim: return "int8-per-dim";
    case QuantMode::Product: return "product";
    }
    return "invalid";
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

Status validate_config(const Config & config, std::string * reason) {
    if (!valid_method(config.method)) {
        return fail(Status::NoDataInvalidConfig, reason);
    }
    if (!valid_quant(config.quant)) {
        return fail(Status::NoDataInvalidConfig, reason);
    }
    if (!valid_dims(config.input_dim, config.output_dim)) {
        return fail(Status::NoDataInvalidShape, reason);
    }
    if (config.method == Method::PcaSvd &&
        config.input_dim > kHardMaxPcaDim) {
        return fail_with(Status::NoDataInvalidConfig, "pca-dim-limit", reason);
    }
    if (config.method == Method::JensenLindenstraussSparse) {
        if (config.jl_density == 0u || config.jl_density > kHardMaxJlDensity ||
            config.jl_density > config.output_dim) {
            return fail(Status::NoDataInvalidConfig, reason);
        }
    }
    if (config.pca_max_sweeps == 0u ||
        config.pca_max_sweeps > kHardMaxSweeps) {
        return fail(Status::NoDataInvalidConfig, reason);
    }
    if (config.quant == QuantMode::Product) {
        if (config.pq_sub_dim == 0u ||
            config.pq_sub_dim > kHardMaxPqSubDim ||
            config.output_dim % config.pq_sub_dim != 0u) {
            return fail(Status::NoDataInvalidConfig, reason);
        }
        if (config.pq_bits != 4u && config.pq_bits != 8u) {
            return fail(Status::NoDataInvalidConfig, reason);
        }
        if (config.pq_iterations == 0u || config.pq_iterations > 64u) {
            return fail(Status::NoDataInvalidConfig, reason);
        }
    }
    if (!std::isfinite(config.target_epsilon) || config.target_epsilon < 0.0) {
        return fail(Status::NoDataInvalidConfig, reason);
    }
    if (!std::isfinite(config.target_delta) || config.target_delta <= 0.0 ||
        config.target_delta >= 1.0) {
        return fail(Status::NoDataInvalidConfig, reason);
    }
    return Status::Ok;
}

Status validate_params(const Params & params, std::string * reason) {
    if (!params.fitted) return fail(Status::NoDataNotFitted, reason);
    if (!valid_method(params.method) || !valid_quant(params.quant)) {
        return fail(Status::NoDataInvalidConfig, reason);
    }
    if (!valid_dims(params.input_dim, params.output_dim)) {
        return fail(Status::NoDataInvalidShape, reason);
    }
    if (params.method == Method::PcaSvd &&
        params.input_dim > kHardMaxPcaDim) {
        return fail(Status::NoDataInvalidConfig, reason);
    }
    uint64_t matrix_count = 0;
    if (mul_overflow_u64(params.output_dim, params.input_dim, &matrix_count) ||
        matrix_count != params.matrix.size()) {
        return fail(Status::NoDataInvalidShape, reason);
    }
    if (!all_finite_vec(params.matrix)) {
        return fail(Status::NoDataNonFinite, reason);
    }
    if (params.method == Method::PcaSvd) {
        if (params.center.size() != params.input_dim) {
            return fail(Status::NoDataInvalidShape, reason);
        }
        if (params.pca_max_sweeps == 0u ||
            params.pca_max_sweeps > kHardMaxSweeps) {
            return fail(Status::NoDataInvalidConfig, reason);
        }
        if (params.jl_density != 0u) {
            return fail(Status::NoDataInvalidConfig, reason);
        }
    } else if (params.method == Method::JensenLindenstraussSparse) {
        if (!params.center.empty()) {
            return fail(Status::NoDataInvalidShape, reason);
        }
        if (params.jl_density == 0u || params.jl_density > kHardMaxJlDensity ||
            params.jl_density > params.output_dim) {
            return fail(Status::NoDataInvalidConfig, reason);
        }
        if (params.pca_max_sweeps != 0u) {
            return fail(Status::NoDataInvalidConfig, reason);
        }
    } else {
        if (!params.center.empty()) {
            return fail(Status::NoDataInvalidShape, reason);
        }
        if (params.jl_density != 0u || params.pca_max_sweeps != 0u) {
            return fail(Status::NoDataInvalidConfig, reason);
        }
    }
    if (!all_finite_vec(params.center)) {
        return fail(Status::NoDataNonFinite, reason);
    }
    if (!all_finite_vec(params.quant_scales) ||
        !all_finite_vec(params.pq_codebooks)) {
        return fail(Status::NoDataNonFinite, reason);
    }
    if (params.quant == QuantMode::None) {
        if (!params.quant_scales.empty() || !params.pq_codebooks.empty() ||
            params.pq_num_subspaces != 0u || params.pq_codebook_size != 0u ||
            params.pq_sub_dim != 0u || params.pq_bits != 0u ||
            params.pq_iterations != 0u) {
            return fail(Status::NoDataInvalidConfig, reason);
        }
    } else if (params.quant == QuantMode::Int8PerDim) {
        if (params.quant_scales.size() != params.output_dim) {
            return fail(Status::NoDataInvalidShape, reason);
        }
        for (float scale : params.quant_scales) {
            if (!std::isfinite(scale) || !(scale > 0.0f)) {
                return fail(Status::NoDataNonFinite, reason);
            }
        }
        if (!params.pq_codebooks.empty() || params.pq_num_subspaces != 0u ||
            params.pq_codebook_size != 0u || params.pq_sub_dim != 0u ||
            params.pq_bits != 0u || params.pq_iterations != 0u) {
            return fail(Status::NoDataInvalidConfig, reason);
        }
    } else {
        if (!params.quant_scales.empty()) {
            return fail(Status::NoDataInvalidShape, reason);
        }
        if (params.pq_sub_dim == 0u ||
            params.pq_sub_dim > kHardMaxPqSubDim ||
            params.output_dim % params.pq_sub_dim != 0u) {
            return fail(Status::NoDataInvalidConfig, reason);
        }
        if (params.pq_bits != 4u && params.pq_bits != 8u) {
            return fail(Status::NoDataInvalidConfig, reason);
        }
        if (params.pq_iterations == 0u || params.pq_iterations > 64u) {
            return fail(Status::NoDataInvalidConfig, reason);
        }
        const uint32_t subspaces = params.output_dim / params.pq_sub_dim;
        const uint32_t codebook_size = 1u << params.pq_bits;
        if (params.pq_num_subspaces != subspaces ||
            params.pq_codebook_size != codebook_size) {
            return fail(Status::NoDataInvalidConfig, reason);
        }
        uint64_t expected = 0;
        if (mul_overflow_u64(subspaces, codebook_size, &expected) ||
            mul_overflow_u64(expected, params.pq_sub_dim, &expected) ||
            expected != params.pq_codebooks.size()) {
            return fail(Status::NoDataInvalidShape, reason);
        }
    }
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// Fit / transform / compress / decompress / reconstruct
// ---------------------------------------------------------------------------

Status fit(const float * data, size_t count, const Config & config,
           Compressor * out, std::string * reason) {
    if (out == nullptr) return fail(Status::NoDataNullBuffer, reason);
    const Status config_status = validate_config(config, reason);
    if (config_status != Status::Ok) return config_status;
    const Status data_status =
        validate_data_matrix(data, count, config.input_dim, reason);
    if (data_status != Status::Ok) return data_status;
    if (count > kHardMaxSamples) {
        return fail(Status::NoDataShapeOverflow, reason);
    }
    if (config.method == Method::PcaSvd && count < 2u) {
        return fail(Status::NoDataInsufficientSamples, reason);
    }
    if (config.quant == QuantMode::Product &&
        count < (static_cast<size_t>(1u) << config.pq_bits)) {
        return fail(Status::NoDataInsufficientSamples, reason);
    }

    Params params;
    params.method = config.method;
    params.quant = config.quant;
    params.input_dim = config.input_dim;
    params.output_dim = config.output_dim;
    params.seed = config.seed;
    params.fitted = true;

    if (config.method == Method::PcaSvd) {
        params.pca_max_sweeps = config.pca_max_sweeps;
        const Status status = fit_pca(data, count, config, &params, reason);
        if (status != Status::Ok) return status;
    } else {
        uint64_t work = required_matrix_ops(count, config.output_dim,
                                            config.input_dim);
        if (work > kHardMaxFitOps) {
            return fail(Status::NoDataShapeOverflow, reason);
        }
        if (config.method == Method::JensenLindenstraussSparse) {
            params.jl_density = config.jl_density;
            generate_sparse_jl(config.output_dim, config.input_dim,
                               config.jl_density, config.seed, &params.matrix);
        } else {
            generate_dense_jl(config.output_dim, config.input_dim, config.seed,
                              &params.matrix);
        }
    }

    const Status quant_status =
        fit_quantization(data, count, config, &params, reason);
    if (quant_status != Status::Ok) return quant_status;

    const Status params_status = validate_params(params, reason);
    if (params_status != Status::Ok) return params_status;

    out->config = config;
    out->params = std::move(params);
    return Status::Ok;
}

Status transform(const Compressor & compressor, const float * input,
                 std::vector<float> * out, std::string * reason) {
    if (out == nullptr) return fail(Status::NoDataNullBuffer, reason);
    const Status params_status = validate_params(compressor.params, reason);
    if (params_status != Status::Ok) return params_status;
    if (input == nullptr) return fail(Status::NoDataNullBuffer, reason);
    if (!all_finite(input, compressor.params.input_dim)) {
        return fail(Status::NoDataNonFinite, reason);
    }
    project_one(compressor.params, input, out);
    if (!all_finite_vec(*out)) {
        return fail(Status::NoDataNonFinite, reason);
    }
    return Status::Ok;
}

Status compress(const Compressor & compressor, const float * input,
                CompressedVector * out, std::string * reason) {
    if (out == nullptr) return fail(Status::NoDataNullBuffer, reason);
    const Status params_status = validate_params(compressor.params, reason);
    if (params_status != Status::Ok) return params_status;
    if (input == nullptr) return fail(Status::NoDataNullBuffer, reason);
    if (!all_finite(input, compressor.params.input_dim)) {
        return fail(Status::NoDataNonFinite, reason);
    }
    std::vector<float> reduced;
    project_one(compressor.params, input, &reduced);
    if (!all_finite_vec(reduced)) {
        return fail(Status::NoDataNonFinite, reason);
    }

    const Params & params = compressor.params;
    CompressedVector result;
    result.input_dim = params.input_dim;
    result.output_dim = params.output_dim;
    result.quant = params.quant;
    switch (params.quant) {
    case QuantMode::None:
        result.values = std::move(reduced);
        break;
    case QuantMode::Int8PerDim:
        result.int8_codes.resize(params.output_dim);
        for (uint32_t j = 0; j < params.output_dim; ++j) {
            const double scaled =
                static_cast<double>(reduced[j]) /
                static_cast<double>(params.quant_scales[j]);
            long code = std::lround(scaled);
            if (code > 127) code = 127;
            if (code < -127) code = -127;
            result.int8_codes[j] = static_cast<int8_t>(code);
        }
        break;
    case QuantMode::Product: {
        result.pq_codes.resize(params.pq_num_subspaces);
        const uint32_t sub_dim = params.pq_sub_dim;
        const uint32_t codebook_size = params.pq_codebook_size;
        for (uint32_t s = 0; s < params.pq_num_subspaces; ++s) {
            const float * point = reduced.data() + s * sub_dim;
            const float * base =
                params.pq_codebooks.data() +
                static_cast<size_t>(s) * codebook_size * sub_dim;
            uint32_t best = 0;
            double best_dist = std::numeric_limits<double>::infinity();
            for (uint32_t c = 0; c < codebook_size; ++c) {
                const float * centroid =
                    base + static_cast<size_t>(c) * sub_dim;
                double dist = 0.0;
                for (uint32_t j = 0; j < sub_dim; ++j) {
                    const double delta = static_cast<double>(point[j]) -
                                         static_cast<double>(centroid[j]);
                    dist += delta * delta;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best = c;
                }
            }
            result.pq_codes[s] = static_cast<uint8_t>(best);
        }
        break;
    }
    }
    *out = std::move(result);
    return Status::Ok;
}

Status decompress(const Compressor & compressor,
                  const CompressedVector & compressed, std::vector<float> * out,
                  std::string * reason) {
    if (out == nullptr) return fail(Status::NoDataNullBuffer, reason);
    const Status params_status = validate_params(compressor.params, reason);
    if (params_status != Status::Ok) return params_status;
    const Params & params = compressor.params;
    if (compressed.input_dim != params.input_dim ||
        compressed.output_dim != params.output_dim ||
        compressed.quant != params.quant) {
        return fail(Status::NoDataInvalidShape, reason);
    }
    std::vector<float> result(params.output_dim, 0.0f);
    switch (params.quant) {
    case QuantMode::None:
        if (compressed.values.size() != params.output_dim ||
            !compressed.int8_codes.empty() || !compressed.pq_codes.empty()) {
            return fail(Status::NoDataInvalidShape, reason);
        }
        if (!all_finite_vec(compressed.values)) {
            return fail(Status::NoDataNonFinite, reason);
        }
        result = compressed.values;
        break;
    case QuantMode::Int8PerDim:
        if (compressed.int8_codes.size() != params.output_dim ||
            !compressed.values.empty() || !compressed.pq_codes.empty()) {
            return fail(Status::NoDataInvalidShape, reason);
        }
        for (uint32_t j = 0; j < params.output_dim; ++j) {
            result[j] = static_cast<float>(
                static_cast<double>(compressed.int8_codes[j]) *
                static_cast<double>(params.quant_scales[j]));
            if (!std::isfinite(result[j])) {
                return fail(Status::NoDataNonFinite, reason);
            }
        }
        break;
    case QuantMode::Product:
        if (compressed.pq_codes.size() != params.pq_num_subspaces ||
            !compressed.values.empty() || !compressed.int8_codes.empty()) {
            return fail(Status::NoDataInvalidShape, reason);
        }
        for (uint32_t s = 0; s < params.pq_num_subspaces; ++s) {
            const uint32_t code = compressed.pq_codes[s];
            if (code >= params.pq_codebook_size) {
                return fail(Status::NoDataInvalidShape, reason);
            }
            const float * centroid =
                params.pq_codebooks.data() +
                (static_cast<size_t>(s) * params.pq_codebook_size + code) *
                    params.pq_sub_dim;
            for (uint32_t j = 0; j < params.pq_sub_dim; ++j) {
                result[s * params.pq_sub_dim + j] = centroid[j];
            }
        }
        if (!all_finite_vec(result)) {
            return fail(Status::NoDataNonFinite, reason);
        }
        break;
    }
    *out = std::move(result);
    return Status::Ok;
}

Status reconstruct(const Compressor & compressor,
                   const CompressedVector & compressed, std::vector<float> * out,
                   std::string * reason) {
    if (out == nullptr) return fail(Status::NoDataNullBuffer, reason);
    const Status params_status = validate_params(compressor.params, reason);
    if (params_status != Status::Ok) return params_status;
    std::vector<float> reduced;
    const Status status = decompress(compressor, compressed, &reduced, reason);
    if (status != Status::Ok) return status;
    const Params & params = compressor.params;
    const uint32_t d = params.input_dim;
    const uint32_t k = params.output_dim;
    std::vector<float> result(d, 0.0f);
    for (uint32_t i = 0; i < d; ++i) {
        double sum = 0.0;
        for (uint32_t r = 0; r < k; ++r) {
            sum += static_cast<double>(
                       params.matrix[static_cast<size_t>(r) * d + i]) *
                   static_cast<double>(reduced[r]);
        }
        if (!params.center.empty()) {
            sum += static_cast<double>(params.center[i]);
        }
        result[i] = static_cast<float>(sum);
        if (!std::isfinite(result[i])) {
            return fail(Status::NoDataNonFinite, reason);
        }
    }
    *out = std::move(result);
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// Reduction, metrics, bounds, calibration
// ---------------------------------------------------------------------------

Status reduction_report(const Compressor & compressor, ReductionReport * out,
                        std::string * reason) {
    if (out == nullptr) return fail(Status::NoDataNullBuffer, reason);
    const Status params_status = validate_params(compressor.params, reason);
    if (params_status != Status::Ok) return params_status;
    const Params & params = compressor.params;
    ReductionReport report;
    report.input_dim = params.input_dim;
    report.output_dim = params.output_dim;
    report.dimension_ratio =
        static_cast<double>(params.input_dim) /
        static_cast<double>(params.output_dim);
    report.raw_bytes =
        static_cast<uint64_t>(params.input_dim) * sizeof(float);
    report.reduced_float_bytes =
        static_cast<uint64_t>(params.output_dim) * sizeof(float);
    switch (params.quant) {
    case QuantMode::None:
        report.compressed_bytes = report.reduced_float_bytes;
        break;
    case QuantMode::Int8PerDim:
        report.compressed_bytes = params.output_dim;
        break;
    case QuantMode::Product:
        report.compressed_bytes = params.pq_num_subspaces;
        break;
    }
    if (report.compressed_bytes == 0u) {
        return fail(Status::NoDataInvalidConfig, reason);
    }
    report.compressed_byte_ratio =
        static_cast<double>(report.raw_bytes) /
        static_cast<double>(report.compressed_bytes);
    *out = report;
    return Status::Ok;
}

Status cosine_similarity(const float * a, const float * b, size_t dim,
                         double * out, std::string * reason) {
    if (out == nullptr) return fail(Status::NoDataNullBuffer, reason);
    if (dim == 0u) return fail(Status::NoDataEmpty, reason);
    if (dim > kHardMaxDim) return fail(Status::NoDataInvalidShape, reason);
    if (a == nullptr || b == nullptr) {
        return fail(Status::NoDataNullBuffer, reason);
    }
    if (!all_finite(a, dim) || !all_finite(b, dim)) {
        return fail(Status::NoDataNonFinite, reason);
    }
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        const double x = static_cast<double>(a[i]);
        const double y = static_cast<double>(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (!(na > 0.0) || !(nb > 0.0)) {
        return fail(Status::NoDataZeroVector, reason);
    }
    const double den = std::sqrt(na * nb);
    if (!(den > 0.0) || !std::isfinite(den)) {
        return fail(Status::NoDataZeroVector, reason);
    }
    *out = dot / den;
    return Status::Ok;
}

Status l2_distance(const float * a, const float * b, size_t dim, double * out,
                   std::string * reason) {
    if (out == nullptr) return fail(Status::NoDataNullBuffer, reason);
    if (dim == 0u) return fail(Status::NoDataEmpty, reason);
    if (dim > kHardMaxDim) return fail(Status::NoDataInvalidShape, reason);
    if (a == nullptr || b == nullptr) {
        return fail(Status::NoDataNullBuffer, reason);
    }
    if (!all_finite(a, dim) || !all_finite(b, dim)) {
        return fail(Status::NoDataNonFinite, reason);
    }
    *out = std::sqrt(l2_sq_raw(a, b, dim));
    if (!std::isfinite(*out)) {
        return fail(Status::NoDataNonFinite, reason);
    }
    return Status::Ok;
}

Status measure_distortion(const Compressor & compressor, const float * data,
                          size_t count, DistortionStats * out,
                          std::string * reason) {
    if (out == nullptr) return fail(Status::NoDataNullBuffer, reason);
    const Status params_status = validate_params(compressor.params, reason);
    if (params_status != Status::Ok) return params_status;
    const uint32_t d = compressor.params.input_dim;
    const Status data_status = validate_data_matrix(data, count, d, reason);
    if (data_status != Status::Ok) return data_status;

    DistortionStats stats;
    stats.count = count;
    stats.min_cosine = 1.0;
    double cosine_sum = 0.0;
    double l2_sum = 0.0;
    double rel_sum = 0.0;
    CompressedVector compressed;
    std::vector<float> reconstructed;
    for (size_t i = 0; i < count; ++i) {
        const float * x = data + i * d;
        Status status = compress(compressor, x, &compressed, reason);
        if (status != Status::Ok) return status;
        status = reconstruct(compressor, compressed, &reconstructed, reason);
        if (status != Status::Ok) return status;

        double dot = 0.0;
        double nx = 0.0;
        double nr = 0.0;
        double l2_sq = 0.0;
        double max_abs = 0.0;
        for (uint32_t j = 0; j < d; ++j) {
            const double xv = static_cast<double>(x[j]);
            const double rv = static_cast<double>(reconstructed[j]);
            dot += xv * rv;
            nx += xv * xv;
            nr += rv * rv;
            const double delta = xv - rv;
            l2_sq += delta * delta;
            max_abs = std::max(max_abs, std::fabs(delta));
        }
        const double nx_norm = std::sqrt(nx);
        const double nr_norm = std::sqrt(nr);
        double cosine = 0.0;
        if (nx_norm > 1e-30 && nr_norm > 1e-30) {
            cosine = dot / (nx_norm * nr_norm);
        } else if (nx_norm <= 1e-30 && nr_norm <= 1e-30) {
            cosine = 1.0;
        }
        const double l2 = std::sqrt(l2_sq);
        const double rel = l2 / std::max(nx_norm, 1e-12);
        cosine_sum += cosine;
        l2_sum += l2;
        rel_sum += rel;
        stats.min_cosine = std::min(stats.min_cosine, cosine);
        stats.max_l2 = std::max(stats.max_l2, l2);
        stats.max_abs = std::max(stats.max_abs, max_abs);
    }
    const double denom = static_cast<double>(count);
    stats.mean_cosine = cosine_sum / denom;
    stats.mean_l2 = l2_sum / denom;
    stats.mean_relative_l2 = rel_sum / denom;
    if (!std::isfinite(stats.mean_cosine) || !std::isfinite(stats.mean_l2) ||
        !std::isfinite(stats.mean_relative_l2) ||
        !std::isfinite(stats.max_abs)) {
        return fail(Status::NoDataNonFinite, reason);
    }
    *out = stats;
    return Status::Ok;
}

Status empirical_epsilon_delta(const Compressor & compressor, const float * data,
                               size_t count, double delta, double target_epsilon,
                               EmpiricalBound * out, std::string * reason) {
    if (out == nullptr) return fail(Status::NoDataNullBuffer, reason);
    const Status params_status = validate_params(compressor.params, reason);
    if (params_status != Status::Ok) return params_status;
    if (!std::isfinite(delta) || delta <= 0.0 || delta >= 1.0) {
        return fail(Status::NoDataInvalidConfig, reason);
    }
    if (!std::isfinite(target_epsilon) || target_epsilon < 0.0) {
        return fail(Status::NoDataInvalidConfig, reason);
    }
    const uint32_t d = compressor.params.input_dim;
    const uint32_t k = compressor.params.output_dim;
    const Status data_status = validate_data_matrix(data, count, d, reason);
    if (data_status != Status::Ok) return data_status;
    if (count < 2u) {
        return fail(Status::NoDataInsufficientSamples, reason);
    }
    uint64_t reduced_elements = 0;
    if (mul_overflow_u64(static_cast<uint64_t>(count), k,
                         &reduced_elements) ||
        reduced_elements > kHardMaxElements) {
        return fail(Status::NoDataShapeOverflow, reason);
    }

    // Pairwise distance distortion is measured on the decompressed reduced
    // embeddings against the original input vectors. For PCA (orthonormal
    // basis, common mean) this equals reconstruction-space distortion; for JL
    // it is the actual projection distortion covered by the JL epsilon bound.
    std::vector<float> reduced_all(static_cast<size_t>(reduced_elements), 0.0f);
    CompressedVector compressed;
    std::vector<float> one;
    for (size_t i = 0; i < count; ++i) {
        Status status = compress(compressor, data + i * d, &compressed, reason);
        if (status != Status::Ok) return status;
        status = decompress(compressor, compressed, &one, reason);
        if (status != Status::Ok) return status;
        std::copy(one.begin(), one.end(),
                  reduced_all.begin() + static_cast<size_t>(i) * k);
    }

    std::vector<std::pair<size_t, size_t>> pairs;
    if (count <= 128u) {
        pairs.reserve(count * (count - 1u) / 2u);
        for (size_t i = 0; i < count; ++i) {
            for (size_t j = i + 1u; j < count; ++j) {
                pairs.emplace_back(i, j);
            }
        }
    } else {
        pairs.reserve(4096u);
        Rng rng(static_cast<uint64_t>(compressor.params.seed) ^
                0x7F4A7C159E3779B9ull);
        while (pairs.size() < 4096u) {
            const size_t i = static_cast<size_t>(rng.next() % count);
            const size_t j = static_cast<size_t>(rng.next() % count);
            if (i != j) pairs.emplace_back(std::min(i, j), std::max(i, j));
        }
    }

    std::vector<double> distortions;
    distortions.reserve(pairs.size());
    double max_epsilon = 0.0;
    for (const auto & pair : pairs) {
        const float * xa = data + pair.first * d;
        const float * xb = data + pair.second * d;
        const float * ra = reduced_all.data() + pair.first * k;
        const float * rb = reduced_all.data() + pair.second * k;
        const double original = l2_sq_raw(xa, xb, d);
        if (!(original > 1e-18)) continue;
        const double distorted = l2_sq_raw(ra, rb, k);
        const double epsilon = std::fabs(distorted / original - 1.0);
        if (!std::isfinite(epsilon)) {
            return fail(Status::NoDataNonFinite, reason);
        }
        distortions.push_back(epsilon);
        max_epsilon = std::max(max_epsilon, epsilon);
    }
    if (distortions.empty()) {
        return fail(Status::NoDataZeroVector, reason);
    }
    std::sort(distortions.begin(), distortions.end());
    const double target_quantile = 1.0 - delta;
    size_t index = static_cast<size_t>(
        std::ceil(target_quantile * static_cast<double>(distortions.size())));
    if (index == 0u) index = 1u;
    if (index > distortions.size()) index = distortions.size();
    const double empirical_epsilon = distortions[index - 1u];

    EmpiricalBound bound;
    bound.pairs = distortions.size();
    bound.delta = delta;
    bound.empirical_epsilon = empirical_epsilon;
    bound.max_epsilon = max_epsilon;
    size_t within = 0;
    for (double value : distortions) {
        if (value <= target_epsilon) ++within;
    }
    bound.within_fraction = static_cast<double>(within) /
                            static_cast<double>(distortions.size());
    bound.target_epsilon = target_epsilon;
    bound.passed = empirical_epsilon <= target_epsilon;
    *out = bound;
    return Status::Ok;
}

Status jl_epsilon_bound(uint32_t reduced_dim, uint64_t count, double delta,
                        double * out, std::string * reason) {
    if (out == nullptr) return fail(Status::NoDataNullBuffer, reason);
    if (reduced_dim == 0u || reduced_dim > kHardMaxOutDim) {
        return fail(Status::NoDataInvalidShape, reason);
    }
    if (count < 2u) {
        return fail(Status::NoDataInsufficientSamples, reason);
    }
    if (!std::isfinite(delta) || delta <= 0.0 || delta >= 1.0) {
        return fail(Status::NoDataInvalidConfig, reason);
    }
    const double n = static_cast<double>(count);
    const double value = 4.0 * std::log(2.0 * n / delta) /
                         static_cast<double>(reduced_dim);
    if (!(value >= 0.0) || !std::isfinite(value)) {
        return fail(Status::NoDataNonFinite, reason);
    }
    *out = std::sqrt(value);
    return Status::Ok;
}

Status calibrate(const float * data, size_t count, const Config & config,
                 Compressor * out, CalibrationReport * report,
                 std::string * reason) {
    if (out == nullptr || report == nullptr) {
        return fail(Status::NoDataNullBuffer, reason);
    }
    const Status config_status = validate_config(config, reason);
    if (config_status != Status::Ok) return config_status;
    const uint32_t d = config.input_dim;
    const Status data_status = validate_data_matrix(data, count, d, reason);
    if (data_status != Status::Ok) return data_status;
    if (count < 4u) {
        return fail(Status::NoDataInsufficientSamples, reason);
    }
    const size_t train_count = (count * 7u) / 10u;
    const size_t holdout_count = count - train_count;
    if (train_count < 2u || holdout_count < 2u) {
        return fail(Status::NoDataInsufficientSamples, reason);
    }

    std::vector<size_t> indices(count);
    for (size_t i = 0; i < count; ++i) indices[i] = i;
    Rng rng(static_cast<uint64_t>(config.seed) ^ 0x9E3779B97F4A7C15ull);
    for (size_t i = count - 1u; i > 0u; --i) {
        const size_t j = static_cast<size_t>(rng.next() % (i + 1u));
        std::swap(indices[i], indices[j]);
    }
    std::vector<float> train(train_count * d, 0.0f);
    std::vector<float> holdout(holdout_count * d, 0.0f);
    for (size_t i = 0; i < train_count; ++i) {
        std::copy(data + indices[i] * d, data + (indices[i] + 1u) * d,
                  train.begin() + i * d);
    }
    for (size_t i = 0; i < holdout_count; ++i) {
        const size_t src = indices[train_count + i];
        std::copy(data + src * d, data + (src + 1u) * d,
                  holdout.begin() + i * d);
    }

    Compressor fitted;
    const Status fit_status =
        fit(train.data(), train_count, config, &fitted, reason);
    if (fit_status != Status::Ok) return fit_status;

    DistortionStats stats;
    Status status =
        measure_distortion(fitted, holdout.data(), holdout_count, &stats, reason);
    if (status != Status::Ok) return status;
    EmpiricalBound bound;
    status = empirical_epsilon_delta(fitted, holdout.data(), holdout_count,
                                     config.target_delta,
                                     config.target_epsilon, &bound, reason);
    if (status != Status::Ok) return status;

    CalibrationReport result;
    result.total_count = count;
    result.train_count = train_count;
    result.holdout_count = holdout_count;
    result.target_epsilon = config.target_epsilon;
    result.target_delta = config.target_delta;
    result.bound = bound;
    result.holdout_distortion = stats;
    result.passed = bound.passed;
    *report = result;
    *out = std::move(fitted);
    if (!result.passed) {
        return fail(Status::RedBoundMissed, reason);
    }
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// Retrieval
// ---------------------------------------------------------------------------

Status evaluate_retrieval(const Compressor & compressor, const float * database,
                          size_t db_count, const float * queries,
                          size_t query_count, uint32_t k, RetrievalReport * out,
                          std::string * reason) {
    if (out == nullptr) return fail(Status::NoDataNullBuffer, reason);
    const Status params_status = validate_params(compressor.params, reason);
    if (params_status != Status::Ok) return params_status;
    const uint32_t d = compressor.params.input_dim;
    const Status db_status = validate_data_matrix(database, db_count, d, reason);
    if (db_status != Status::Ok) return db_status;
    const Status q_status = validate_data_matrix(queries, query_count, d, reason);
    if (q_status != Status::Ok) return q_status;
    if (k == 0u || k > db_count) {
        return fail(Status::NoDataInvalidMetric, reason);
    }

    std::vector<float> db_eval;
    std::vector<float> query_eval;
    Status status = reduce_matrix(compressor, database, db_count, &db_eval,
                                  reason);
    if (status != Status::Ok) return status;
    status = reduce_matrix(compressor, queries, query_count, &query_eval,
                           reason);
    if (status != Status::Ok) return status;

    RetrievalReport report;
    report.queries = query_count;
    report.database = db_count;
    report.k = k;
    compute_recall(database, queries, db_count, query_count, d, db_eval.data(),
                   query_eval.data(), compressor.params.output_dim, k,
                   &report.recall_at_k, &report.mean_query_cosine_to_true_top1);
    *out = report;
    return Status::Ok;
}

Status retrieval_benchmark(const float * train, size_t train_count,
                           const float * database, size_t db_count,
                           const float * queries, size_t query_count, uint32_t k,
                           const Config & config, RetrievalBenchmark * out,
                           std::string * reason) {
    if (out == nullptr) return fail(Status::NoDataNullBuffer, reason);
    const Status config_status = validate_config(config, reason);
    if (config_status != Status::Ok) return config_status;
    const uint32_t d = config.input_dim;
    const Status train_status = validate_data_matrix(train, train_count, d, reason);
    if (train_status != Status::Ok) return train_status;
    const Status db_status = validate_data_matrix(database, db_count, d, reason);
    if (db_status != Status::Ok) return db_status;
    const Status q_status = validate_data_matrix(queries, query_count, d, reason);
    if (q_status != Status::Ok) return q_status;
    if (k == 0u || k > db_count) {
        return fail(Status::NoDataInvalidMetric, reason);
    }

    Compressor compressor;
    Status status = fit(train, train_count, config, &compressor, reason);
    if (status != Status::Ok) return status;

    const uint32_t eval_dim = config.output_dim;
    std::vector<float> db_compressed;
    std::vector<float> query_compressed;
    status = reduce_matrix(compressor, database, db_count, &db_compressed,
                           reason);
    if (status != Status::Ok) return status;
    status = reduce_matrix(compressor, queries, query_count, &query_compressed,
                           reason);
    if (status != Status::Ok) return status;

    // Matched naive truncation control: keep the first output_dim coordinates.
    std::vector<float> db_naive(static_cast<size_t>(db_count) * eval_dim, 0.0f);
    std::vector<float> query_naive(static_cast<size_t>(query_count) * eval_dim,
                                   0.0f);
    for (size_t i = 0; i < db_count; ++i) {
        std::copy(database + i * d, database + i * d + eval_dim,
                  db_naive.begin() + i * eval_dim);
    }
    for (size_t i = 0; i < query_count; ++i) {
        std::copy(queries + i * d, queries + i * d + eval_dim,
                  query_naive.begin() + i * eval_dim);
    }

    // Matched dense random-projection control (same output_dim, unquantized).
    Config control_config = config;
    control_config.method = Method::JensenLindenstraussDense;
    control_config.quant = QuantMode::None;
    control_config.seed = config.seed ^ 0x85EBCA6Bu;
    control_config.jl_density = 3u;
    control_config.pca_max_sweeps = 16u;
    control_config.pq_sub_dim = 4u;
    control_config.pq_bits = 4u;
    control_config.pq_iterations = 12u;
    Compressor control;
    status = fit(train, train_count, control_config, &control, reason);
    if (status != Status::Ok) return status;
    std::vector<float> db_random;
    std::vector<float> query_random;
    status = collect_transforms(control, database, db_count, &db_random, reason);
    if (status != Status::Ok) return status;
    status = collect_transforms(control, queries, query_count, &query_random,
                                reason);
    if (status != Status::Ok) return status;

    double compressed_recall = 0.0;
    double naive_recall = 0.0;
    double random_recall = 0.0;
    compute_recall(database, queries, db_count, query_count, d,
                   db_compressed.data(), query_compressed.data(), eval_dim, k,
                   &compressed_recall, nullptr);
    compute_recall(database, queries, db_count, query_count, d,
                   db_naive.data(), query_naive.data(), eval_dim, k,
                   &naive_recall, nullptr);
    compute_recall(database, queries, db_count, query_count, d,
                   db_random.data(), query_random.data(), eval_dim, k,
                   &random_recall, nullptr);

    ReductionReport reduction;
    status = reduction_report(compressor, &reduction, reason);
    if (status != Status::Ok) return status;

    RetrievalBenchmark report;
    report.train_count = train_count;
    report.database_count = db_count;
    report.query_count = query_count;
    report.k = k;
    report.input_dim = config.input_dim;
    report.output_dim = config.output_dim;
    report.compressed_recall_at_k = compressed_recall;
    report.naive_truncation_recall_at_k = naive_recall;
    report.random_projection_recall_at_k = random_recall;
    report.dimension_ratio = reduction.dimension_ratio;
    report.compressed_byte_ratio = reduction.compressed_byte_ratio;
    report.compressed_beats_or_matches_naive =
        compressed_recall + 1e-12 >= naive_recall;
    *out = report;
    if (!report.compressed_beats_or_matches_naive) {
        return fail(Status::RedRetrievalDegraded, reason);
    }
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// Parameter serialization
// ---------------------------------------------------------------------------

Status serialize_params(const Compressor & compressor, std::vector<uint8_t> * out,
                        std::string * reason) {
    if (out == nullptr) return fail(Status::NoDataNullBuffer, reason);
    const Status params_status = validate_params(compressor.params, reason);
    if (params_status != Status::Ok) return params_status;
    const Params & params = compressor.params;

    uint64_t count_sum = 0;
    uint64_t total_bytes = 0;
    if (add_overflow_u64(params.center.size(), params.matrix.size(),
                         &count_sum) ||
        add_overflow_u64(count_sum, params.quant_scales.size(), &count_sum) ||
        add_overflow_u64(count_sum, params.pq_codebooks.size(), &count_sum) ||
        mul_overflow_u64(count_sum, sizeof(float), &total_bytes) ||
        add_overflow_u64(total_bytes, kHeaderBytes, &total_bytes) ||
        add_overflow_u64(total_bytes, sizeof(uint32_t), &total_bytes) ||
        total_bytes > kHardMaxParamsBytes) {
        return fail(Status::NoDataOverflow, reason);
    }

    std::vector<uint8_t> bytes;
    bytes.reserve(static_cast<size_t>(total_bytes));
    for (uint8_t b : kMagicBytes) bytes.push_back(b);
    put_u16(&bytes, static_cast<uint16_t>(kSchemaVersion));
    put_u16(&bytes, static_cast<uint16_t>(kHeaderBytes));
    put_u16(&bytes, static_cast<uint16_t>(params.method));
    put_u16(&bytes, static_cast<uint16_t>(params.quant));
    put_u16(&bytes, 1u); // flags: fitted
    put_u16(&bytes, 0u); // reserved
    put_u32(&bytes, params.input_dim);
    put_u32(&bytes, params.output_dim);
    put_u32(&bytes, params.seed);
    put_u32(&bytes, params.jl_density);
    put_u32(&bytes, params.pca_max_sweeps);
    put_u32(&bytes, params.pq_sub_dim);
    put_u32(&bytes, params.pq_bits);
    put_u32(&bytes, params.pq_iterations);
    put_u32(&bytes, params.pq_num_subspaces);
    put_u32(&bytes, params.pq_codebook_size);
    put_u32(&bytes, static_cast<uint32_t>(params.center.size()));
    put_u32(&bytes, static_cast<uint32_t>(params.matrix.size()));
    put_u32(&bytes, static_cast<uint32_t>(params.quant_scales.size()));
    put_u32(&bytes, static_cast<uint32_t>(params.pq_codebooks.size()));
    for (float value : params.center) put_f32(&bytes, value);
    for (float value : params.matrix) put_f32(&bytes, value);
    for (float value : params.quant_scales) put_f32(&bytes, value);
    for (float value : params.pq_codebooks) put_f32(&bytes, value);
    const uint32_t checksum =
        crc32_bytes(bytes.data(), bytes.size());
    put_u32(&bytes, checksum);
    *out = std::move(bytes);
    return Status::Ok;
}

Status deserialize_params(const uint8_t * bytes, size_t size, Compressor * out,
                          std::string * reason) {
    if (out == nullptr) return fail(Status::NoDataNullBuffer, reason);
    if (bytes == nullptr) return fail(Status::NoDataNullBuffer, reason);
    if (size < static_cast<size_t>(kHeaderBytes) + sizeof(uint32_t)) {
        return fail(Status::NoDataTruncated, reason);
    }
    if (std::memcmp(bytes, kMagicBytes, 4) != 0) {
        return fail(Status::NoDataInvalidHeader, reason);
    }
    if (get_u16(bytes + 4) != kSchemaVersion ||
        get_u16(bytes + 6) != kHeaderBytes) {
        return fail(Status::NoDataInvalidHeader, reason);
    }
    const uint32_t stored_checksum =
        get_u32(bytes + size - sizeof(uint32_t));
    const uint32_t actual_checksum = crc32_bytes(bytes, size - sizeof(uint32_t));
    if (stored_checksum != actual_checksum) {
        return fail(Status::NoDataChecksumMismatch, reason);
    }

    const uint16_t method_raw = get_u16(bytes + 8);
    const uint16_t quant_raw = get_u16(bytes + 10);
    const uint16_t flags = get_u16(bytes + 12);
    const uint16_t reserved = get_u16(bytes + 14);
    if (flags != 1u || reserved != 0u) {
        return fail(Status::NoDataInvalidHeader, reason);
    }
    const Method method = static_cast<Method>(method_raw);
    const QuantMode quant = static_cast<QuantMode>(quant_raw);
    if (!valid_method(method) || !valid_quant(quant)) {
        return fail(Status::NoDataInvalidHeader, reason);
    }

    Params params;
    params.method = method;
    params.quant = quant;
    params.input_dim = get_u32(bytes + 16);
    params.output_dim = get_u32(bytes + 20);
    params.seed = get_u32(bytes + 24);
    params.jl_density = get_u32(bytes + 28);
    params.pca_max_sweeps = get_u32(bytes + 32);
    params.pq_sub_dim = get_u32(bytes + 36);
    params.pq_bits = get_u32(bytes + 40);
    params.pq_iterations = get_u32(bytes + 44);
    params.pq_num_subspaces = get_u32(bytes + 48);
    params.pq_codebook_size = get_u32(bytes + 52);
    const uint32_t center_count = get_u32(bytes + 56);
    const uint32_t matrix_count = get_u32(bytes + 60);
    const uint32_t scale_count = get_u32(bytes + 64);
    const uint32_t codebook_count = get_u32(bytes + 68);
    if (!valid_dims(params.input_dim, params.output_dim)) {
        return fail(Status::NoDataInvalidHeader, reason);
    }

    uint64_t float_count = 0;
    uint64_t expected_bytes = 0;
    uint64_t payload_bytes = 0;
    if (add_overflow_u64(center_count, matrix_count, &float_count) ||
        add_overflow_u64(float_count, scale_count, &float_count) ||
        add_overflow_u64(float_count, codebook_count, &float_count) ||
        mul_overflow_u64(float_count, sizeof(float), &payload_bytes) ||
        add_overflow_u64(payload_bytes, kHeaderBytes + sizeof(uint32_t),
                         &expected_bytes) ||
        expected_bytes > kHardMaxParamsBytes) {
        return fail(Status::NoDataOverflow, reason);
    }
    if (size < expected_bytes) {
        return fail(Status::NoDataTruncated, reason);
    }
    if (size > expected_bytes) {
        return fail(Status::NoDataTrailingData, reason);
    }
    if (center_count > kHardMaxDim ||
        matrix_count > kHardMaxElements ||
        scale_count > kHardMaxOutDim ||
        codebook_count > kHardMaxElements) {
        return fail(Status::NoDataOverflow, reason);
    }

    params.center.resize(center_count);
    params.matrix.resize(matrix_count);
    params.quant_scales.resize(scale_count);
    params.pq_codebooks.resize(codebook_count);
    size_t cursor = kHeaderBytes;
    auto read_floats = [&](std::vector<float> * dest) {
        for (float & value : *dest) {
            value = get_f32(bytes + cursor);
            cursor += sizeof(float);
        }
    };
    read_floats(&params.center);
    read_floats(&params.matrix);
    read_floats(&params.quant_scales);
    read_floats(&params.pq_codebooks);
    params.fitted = true;

    const Status params_status = validate_params(params, reason);
    if (params_status != Status::Ok) return params_status;

    Config config;
    config.method = params.method;
    config.quant = params.quant;
    config.input_dim = params.input_dim;
    config.output_dim = params.output_dim;
    config.seed = params.seed;
    config.jl_density =
        params.method == Method::JensenLindenstraussSparse
            ? params.jl_density
            : Config{}.jl_density;
    config.pca_max_sweeps = params.method == Method::PcaSvd
                                ? params.pca_max_sweeps
                                : Config{}.pca_max_sweeps;
    config.pq_sub_dim = params.quant == QuantMode::Product
                            ? params.pq_sub_dim
                            : Config{}.pq_sub_dim;
    config.pq_bits = params.quant == QuantMode::Product ? params.pq_bits
                                                        : Config{}.pq_bits;
    config.pq_iterations = params.quant == QuantMode::Product
                               ? params.pq_iterations
                               : Config{}.pq_iterations;
    out->config = config;
    out->params = std::move(params);
    return Status::Ok;
}

uint32_t serialized_params_checksum(
    const std::vector<uint8_t> & serialized) noexcept {
    if (serialized.size() < static_cast<size_t>(kHeaderBytes) + sizeof(uint32_t)) {
        return 0u;
    }
    if (std::memcmp(serialized.data(), kMagicBytes, 4) != 0) return 0u;
    if (get_u16(serialized.data() + 4) != kSchemaVersion ||
        get_u16(serialized.data() + 6) != kHeaderBytes) {
        return 0u;
    }
    return get_u32(serialized.data() + serialized.size() - sizeof(uint32_t));
}

} // namespace embedding_compress
} // namespace cyber_llama
