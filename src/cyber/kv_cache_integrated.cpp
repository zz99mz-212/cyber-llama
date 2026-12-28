// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_cache_integrated; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (integration/composition of existing KV modules).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Integrated deterministic compressed-KV cache manager prototype (R241).
// Clean-room classical CPU composition of existing headers/sources; no
// quantum algorithm, speedup or hardware claim. See header for the contract.

#include "cyber_llama/kv_cache_integrated.hpp"

#include "cyber_llama/kv_cache_store.hpp"
#include "cyber_llama/kv_codec_guard.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"
#include "cyber_llama/prefix_tree.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace kvint {

// -----------------------------------------------------------------------------
// Typed status helpers
// -----------------------------------------------------------------------------

const char * kvint_code_reason(KvIntCode code) noexcept {
    switch (code) {
        case KvIntCode::Ok:                    return "OK";
        case KvIntCode::NotFound:              return "NODATA:not-found";
        case KvIntCode::Expired:               return "NODATA:expired";
        case KvIntCode::EmptyPrompt:           return "NODATA:empty-prompt";
        case KvIntCode::SessionClosed:         return "NODATA:session-closed";
        case KvIntCode::InvalidArgument:       return "RED:invalid-argument";
        case KvIntCode::InvalidOwner:          return "RED:invalid-owner";
        case KvIntCode::RightsDenied:          return "RED:rights-denied";
        case KvIntCode::DuplicateSession:      return "RED:duplicate-session";
        case KvIntCode::SessionCapacity:       return "RED:session-capacity";
        case KvIntCode::ByteBudget:            return "RED:byte-budget";
        case KvIntCode::ErrorBudget:           return "RED:error-budget";
        case KvIntCode::CodecError:            return "RED:codec-error";
        case KvIntCode::GuardRejected:         return "RED:guard-rejected";
        case KvIntCode::Tamper:                return "RED:tamper";
        case KvIntCode::StoreError:            return "RED:store-error";
        case KvIntCode::QuotaExceeded:         return "RED:quota-exceeded";
        case KvIntCode::NotEvictable:          return "RED:not-evictable";
        case KvIntCode::InvalidConfig:         return "RED:invalid-config";
        case KvIntCode::FaultInjectionDisabled: return "RED:fault-injection-disabled";
        case KvIntCode::Closed:                return "RED:closed";
        case KvIntCode::Oversize:              return "RED:oversize";
    }
    return "RED:unknown-status";
}

bool kvint_is_red(const std::string & reason) noexcept {
    return reason.compare(0, 4, "RED:") == 0;
}

bool kvint_is_nodata(const std::string & reason) noexcept {
    return reason.compare(0, 7, "NODATA:") == 0;
}

IStatus kvint_status(KvIntCode code, const std::string & detail) {
    IStatus s;
    s.code = code;
    s.reason = kvint_code_reason(code);
    s.detail = detail;
    return s;
}

static IStatus status_with_reason(KvIntCode code, const std::string & reason,
                                  const std::string & detail = std::string()) {
    IStatus s;
    s.code = code;
    s.reason = reason.empty() ? std::string(kvint_code_reason(code)) : reason;
    s.detail = detail;
    return s;
}

std::string kvint_sha256_hex(const void * data, size_t len) {
    const uint8_t * p = (data == nullptr) ? nullptr : static_cast<const uint8_t *>(data);
    return kvguard::sha256_hex(p, len);
}

// -----------------------------------------------------------------------------
// Identity helpers
// -----------------------------------------------------------------------------

std::string Identity::canonical() const {
    return tenant + "/" + session;
}

static bool valid_rights(const std::string & rights) {
    return rights == "public" || rights == "internal" || rights == "restricted";
}

bool Identity::valid(std::string * why) const {
    prefix::OwnerKey key;
    key.tenant = tenant;
    key.session = session;
    if (!key.valid()) {
        if (why != nullptr) *why = "invalid-owner";
        return false;
    }
    kvguard::OwnerKey gkey;
    gkey.tenant = tenant;
    gkey.session = session;
    if (!kvguard::validate_owner_key(gkey, nullptr)) {
        if (why != nullptr) *why = "invalid-owner";
        return false;
    }
    if (!valid_rights(rights)) {
        if (why != nullptr) *why = "rights-denied";
        return false;
    }
    return true;
}

static uint64_t rights_to_mask(const std::string & rights) {
    const uint64_t read_decode = kvguard::kRightRead | kvguard::kRightDecode;
    if (rights == "public") return read_decode | kvguard::kRightExport;
    if (rights == "internal") return read_decode;
    if (rights == "restricted") return read_decode;
    return 0;  // default-deny
}

static uint64_t session_tag(const Identity & id) {
    const std::string s = "cyber-llama.kvint.session.v1\n" + id.canonical();
    const std::string hex = kvguard::sha256_hex(s.data(), s.size());
    uint64_t v = 0;
    for (size_t i = 0; i < 16 && i < hex.size(); ++i) {
        const char c = hex[i];
        uint64_t nib = 0;
        if (c >= '0' && c <= '9') nib = static_cast<uint64_t>(c - '0');
        else if (c >= 'a' && c <= 'f') nib = static_cast<uint64_t>(c - 'a' + 10);
        v = (v << 4) | nib;
    }
    return v;
}

static kvguard::OwnerKey guard_owner(const Identity & id) {
    kvguard::OwnerKey k;
    k.tenant = id.tenant;
    k.session = id.session;
    return k;
}

static kv_cache_store::Ownership store_ownership(const Identity & id) {
    kv_cache_store::Ownership o;
    o.session = id.session;
    o.owner = id.tenant;
    o.rights = id.rights;
    return o;
}

static std::string make_block_key(const Identity & owner, const std::string & chunk_digest,
                                  uint32_t kv_dim) {
    std::string s = "cyber-llama.kvint.key.v1\n";
    s += owner.tenant;
    s += '\n';
    s += owner.session;
    s += '\n';
    s += owner.rights;
    s += '\n';
    s += chunk_digest;
    s += '\n';
    s += std::to_string(kv_dim);
    const std::string hex = kvguard::sha256_hex(s.data(), s.size());
    return "ki1." + hex;
}

std::string IntegratedKvCache::chunk_digest_hex(const int32_t * tokens, size_t n_tokens) {
    const prefix::ChunkDigest d = prefix::prefix_chunk_digest(tokens, n_tokens);
    return prefix::prefix_digest_hex(d);
}

std::string IntegratedKvCache::block_key_for_chunk(const Identity & owner, const int32_t * tokens,
                                                   size_t n_tokens, uint32_t kv_dim) {
    return make_block_key(owner, chunk_digest_hex(tokens, n_tokens), kv_dim);
}

// -----------------------------------------------------------------------------
// Stats / receipt formatting helpers
// -----------------------------------------------------------------------------

static std::string fmt_double(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

static bool is_pow2_u32(uint32_t v) { return v != 0 && (v & (v - 1u)) == 0; }

std::string Stats::canonical() const {
    std::string s = "kvint.stats.v1\n";
    const auto add = [&s](const char * k, uint64_t v) {
        s += k;
        s += '=';
        s += std::to_string(v);
        s += '\n';
    };
    add("blocks_evicted", blocks_evicted);
    add("blocks_expired", blocks_expired);
    add("blocks_hits", blocks_hits);
    add("blocks_misses", blocks_misses);
    add("blocks_pinned", blocks_pinned);
    add("blocks_removed", blocks_removed);
    add("blocks_stored", blocks_stored);
    add("bytes_evicted", bytes_evicted);
    add("bytes_reused", bytes_reused);
    add("bytes_stored_written", bytes_stored_written);
    add("chunks_computed", chunks_computed);
    add("chunks_reused", chunks_reused);
    add("chunks_seen", chunks_seen);
    add("evictions", evictions);
    add("live_blocks", live_blocks);
    add("live_quant_wire_bytes", live_quant_wire_bytes);
    add("live_raw_bytes", live_raw_bytes);
    add("live_stored_bytes", live_stored_bytes);
    add("lossless_fallbacks", lossless_fallbacks);
    add("peak_live_blocks", peak_live_blocks);
    add("peak_live_stored_bytes", peak_live_stored_bytes);
    add("prefill_bytes_saved", prefill_bytes_saved);
    add("prompts", prompts);
    add("raw_bytes_written", raw_bytes_written);
    add("recompute_without_store", recompute_without_store);
    add("recomputes", recomputes);
    add("reject_budget", reject_budget);
    add("reject_codec", reject_codec);
    add("reject_expired", reject_expired);
    add("reject_guard", reject_guard);
    add("reject_missing", reject_missing);
    add("reject_tamper", reject_tamper);
    add("sessions_closed", sessions_closed);
    add("sessions_opened", sessions_opened);
    add("store_errors", store_errors);
    add("tokens_computed", tokens_computed);
    add("tokens_reused", tokens_reused);
    add("tokens_seen", tokens_seen);
    add("wire_bytes_written", wire_bytes_written);
    s += "live_compression_ratio=" + fmt_double(live_compression_ratio) + "\n";
    s += "live_storage_ratio=" + fmt_double(live_storage_ratio) + "\n";
    return s;
}

std::string Stats::sha256() const {
    const std::string c = canonical();
    return kvguard::sha256_hex(c.data(), c.size());
}

// -----------------------------------------------------------------------------
// Status mapping
// -----------------------------------------------------------------------------

static IStatus from_store_status(const kv_cache_store::Status & st) {
    if (st.ok()) return IStatus();
    KvIntCode c = KvIntCode::StoreError;
    switch (st.code) {
        case kv_cache_store::Code::NotFound:   c = KvIntCode::NotFound; break;
        case kv_cache_store::Code::AccessDenied: c = KvIntCode::RightsDenied; break;
        case kv_cache_store::Code::QuotaExceeded: c = KvIntCode::QuotaExceeded; break;
        case kv_cache_store::Code::LimitExceeded: c = KvIntCode::Oversize; break;
        case kv_cache_store::Code::CorruptFrame:
        case kv_cache_store::Code::IndexCorrupt:
        case kv_cache_store::Code::InconsistentJournal:
        case kv_cache_store::Code::Poisoned:   c = KvIntCode::Tamper; break;
        case kv_cache_store::Code::Closed:     c = KvIntCode::Closed; break;
        case kv_cache_store::Code::InvalidArgument: c = KvIntCode::InvalidArgument; break;
        default: c = KvIntCode::StoreError; break;
    }
    return status_with_reason(c, st.reason, "store");
}

static IStatus from_prefix_outcome(const prefix::PrefixOutcome & out) {
    if (out.ok()) return IStatus();
    KvIntCode c = KvIntCode::InvalidArgument;
    switch (out.code) {
        case prefix::PrefixCode::NotFound:       c = KvIntCode::NotFound; break;
        case prefix::PrefixCode::EmptyPrefix:    c = KvIntCode::EmptyPrompt; break;
        case prefix::PrefixCode::SessionClosed:
        case prefix::PrefixCode::SessionCancelled: c = KvIntCode::SessionClosed; break;
        case prefix::PrefixCode::InvalidOwner:   c = KvIntCode::InvalidOwner; break;
        case prefix::PrefixCode::DuplicateSession: c = KvIntCode::DuplicateSession; break;
        case prefix::PrefixCode::SessionCapacity: c = KvIntCode::SessionCapacity; break;
        case prefix::PrefixCode::Oversize:       c = KvIntCode::Oversize; break;
        case prefix::PrefixCode::MaxDepth:       c = KvIntCode::Oversize; break;
        case prefix::PrefixCode::Tamper:         c = KvIntCode::Tamper; break;
        case prefix::PrefixCode::CrossSessionLeak: c = KvIntCode::RightsDenied; break;
        case prefix::PrefixCode::NotEvictable:   c = KvIntCode::NotEvictable; break;
        case prefix::PrefixCode::ByteBudget:
        case prefix::PrefixCode::QuotaExceeded:  c = KvIntCode::ByteBudget; break;
        case prefix::PrefixCode::NodeBudget:     c = KvIntCode::ByteBudget; break;
        default:                                  c = KvIntCode::InvalidArgument; break;
    }
    return status_with_reason(c, out.reason, "prefix");
}

// -----------------------------------------------------------------------------
// Config validation
// -----------------------------------------------------------------------------

IStatus manager_config_valid(const ManagerConfig & cfg) {
    if (cfg.chunk_tokens < 1 || cfg.chunk_tokens > prefix::kPrefixMaxChunkTokens) {
        return kvint_status(KvIntCode::InvalidConfig, "chunk-tokens");
    }
    if (cfg.bit_ladder_len > cfg.bit_ladder.size()) {
        return kvint_status(KvIntCode::InvalidConfig, "ladder-len");
    }
    for (size_t i = 0; i < cfg.bit_ladder_len; ++i) {
        if (cfg.bit_ladder[i] < 2 || cfg.bit_ladder[i] > 16) {
            return kvint_status(KvIntCode::InvalidConfig, "ladder-bits");
        }
    }
    if (!cfg.force_lossless && !cfg.lossless_fallback && cfg.bit_ladder_len == 0) {
        return kvint_status(KvIntCode::InvalidConfig, "no-codec-path");
    }
    if (!std::isfinite(cfg.max_rel_error) || cfg.max_rel_error < 0.0) {
        return kvint_status(KvIntCode::InvalidConfig, "max-rel-error");
    }
    if (cfg.quant_block_size < 1 || cfg.quant_block_size > 4096) {
        return kvint_status(KvIntCode::InvalidConfig, "quant-block-size");
    }
    if (cfg.rotate && !is_pow2_u32(cfg.quant_block_size)) {
        return kvint_status(KvIntCode::InvalidConfig, "rotate-block-size");
    }
    if (cfg.tree_max_bytes < prefix::kPrefixNodeOverheadBytes) {
        return kvint_status(KvIntCode::InvalidConfig, "tree-max-bytes");
    }
    if (cfg.tree_max_nodes < 1 || cfg.tree_max_depth < 1 || cfg.max_sessions < 1) {
        return kvint_status(KvIntCode::InvalidConfig, "tree-bounds");
    }
    prefix::TreeConfig tc;
    tc.chunk_tokens = cfg.chunk_tokens;
    tc.max_bytes = cfg.tree_max_bytes;
    tc.max_nodes = cfg.tree_max_nodes;
    tc.max_depth = cfg.tree_max_depth;
    tc.max_sessions = cfg.max_sessions;
    tc.auto_evict = cfg.tree_auto_evict;
    const prefix::PrefixOutcome po = prefix::prefix_tree_config_valid(tc);
    if (!po.ok()) {
        return status_with_reason(KvIntCode::InvalidConfig, po.reason, "tree-config");
    }
    if (!cfg.root_dir.empty()) {
        if (cfg.store_max_payload_bytes < 256 || cfg.store_quota_bytes < 256 ||
            cfg.store_max_blocks < 1 || cfg.store_max_file_bytes < 256) {
            return kvint_status(KvIntCode::InvalidConfig, "store-bounds");
        }
    }
    return IStatus();
}

// -----------------------------------------------------------------------------
// Integrated manager implementation
// -----------------------------------------------------------------------------

struct IntegratedKvCache::Impl {
    ManagerConfig cfg;
    IStatus open_st;
    bool opened = false;

    std::unique_ptr<prefix::PromptPrefixTree> tree;
    std::unique_ptr<kv_cache_store::KvCacheStore> store;
    std::unique_ptr<kvguard::KvCodecGuard> guard;

    struct MemEntry {
        kv_cache_store::Ownership ownership;
        std::vector<uint8_t> payload;
    };
    std::map<std::string, MemEntry> mem;

    struct SessionRec {
        uint64_t id = 0;
        Identity identity;
        uint64_t quota_bytes = 0;
    };
    std::map<uint64_t, SessionRec> sessions;

    std::map<std::string, BlockInfo> blocks;
    uint64_t tick = 0;
    Stats st;
    uint64_t live_raw = 0;
    uint64_t live_quant = 0;
    uint64_t live_stored = 0;

    // --- storage seam --------------------------------------------------------

    IStatus storage_put(const Identity & id, const std::string & key,
                        const std::vector<uint8_t> & payload) {
        if (store) {
            kv_cache_store::PutResult pr;
            pr = store->put(store_ownership(id), key, kv_cache_store::ArtifactKind::KvBlock,
                            payload);
            return from_store_status(pr.status);
        }
        auto it = mem.find(key);
        if (it != mem.end()) {
            if (!(it->second.ownership == store_ownership(id))) {
                return status_with_reason(KvIntCode::RightsDenied, "RED:rights-denied",
                                          "memory-owner-mismatch");
            }
            it->second.payload = payload;
        } else {
            MemEntry entry;
            entry.ownership = store_ownership(id);
            entry.payload = payload;
            mem.emplace(key, std::move(entry));
        }
        return IStatus();
    }

    IStatus storage_get(const Identity & id, const std::string & key,
                        std::vector<uint8_t> & out) {
        out.clear();
        if (store) {
            kv_cache_store::Status s = store->get(store_ownership(id), key, out, nullptr);
            if (s.ok()) return IStatus();
            return from_store_status(s);
        }
        auto it = mem.find(key);
        if (it == mem.end()) {
            return kvint_status(KvIntCode::NotFound);
        }
        if (!(it->second.ownership == store_ownership(id))) {
            return status_with_reason(KvIntCode::RightsDenied, "RED:rights-denied",
                                      "memory-owner-mismatch");
        }
        out = it->second.payload;
        return IStatus();
    }

    IStatus storage_remove(const Identity & id, const std::string & key) {
        if (store) {
            kv_cache_store::Status s = store->remove(store_ownership(id), key, nullptr);
            if (s.ok()) return IStatus();
            if (s.code == kv_cache_store::Code::NotFound) return IStatus();
            return from_store_status(s);
        }
        auto it = mem.find(key);
        if (it == mem.end()) return IStatus();
        if (!(it->second.ownership == store_ownership(id))) {
            return status_with_reason(KvIntCode::RightsDenied, "RED:rights-denied",
                                      "memory-owner-mismatch");
        }
        mem.erase(it);
        return IStatus();
    }

    // --- chunking ------------------------------------------------------------

    struct ChunkRef {
        size_t offset = 0;
        size_t length = 0;
        std::string digest_hex;
    };

    std::vector<ChunkRef> chunkify(const std::vector<int32_t> & tokens) const {
        std::vector<ChunkRef> out;
        const size_t chunk = static_cast<size_t>(cfg.chunk_tokens);
        for (size_t off = 0; off < tokens.size(); off += chunk) {
            const size_t len = std::min(chunk, tokens.size() - off);
            ChunkRef c;
            c.offset = off;
            c.length = len;
            c.digest_hex = chunk_digest_hex(tokens.data() + off, len);
            out.push_back(std::move(c));
        }
        return out;
    }

    // --- block metadata helpers ---------------------------------------------

    BlockInfo make_info(const Identity & id, const std::string & key,
                        const std::string & digest_hex, uint32_t tokens, uint32_t kv_dim,
                        uint32_t elements, const kvquant::KvQuantStats & qs, bool lossless,
                        const std::vector<uint8_t> & qwire, const std::vector<uint8_t> & payload,
                        double rel_error, bool fallback_used) const {
        (void)fallback_used;
        BlockInfo info;
        info.key = key;
        info.chunk_digest = digest_hex;
        info.owner = id;
        info.tokens = tokens;
        info.kv_dim = kv_dim;
        info.elements = elements;
        info.bits = qs.bits_used;
        info.lossless = lossless;
        info.rotated = qs.rotated;
        info.pinned = false;
        info.hits = 0;
        info.created_tick = tick;
        info.last_used_tick = tick;
        if (cfg.block_ttl_ticks > 0) {
            info.expires_tick = (std::numeric_limits<uint64_t>::max() - tick < cfg.block_ttl_ticks)
                                    ? std::numeric_limits<uint64_t>::max()
                                    : tick + cfg.block_ttl_ticks;
        } else {
            info.expires_tick = 0;
        }
        info.raw_bytes = static_cast<uint64_t>(elements) * sizeof(float);
        info.quant_wire_bytes = qwire.size();
        info.stored_bytes = payload.size();
        info.rel_error = rel_error;
        info.quant_sha256 = kvguard::sha256_hex(qwire.data(), qwire.size());
        info.stored_sha256 = kvguard::sha256_hex(payload.data(), payload.size());
        return info;
    }

    bool build_guard_payload(const BlockInfo & info, const std::vector<uint8_t> & qwire,
                             std::vector<uint8_t> & payload, IStatus & failure) const {
        kvguard::EnvelopeSpec spec;
        spec.codec_id = "kvquant.v1";
        spec.config = "bits=" + std::to_string(info.bits) +
                      ";dim=" + std::to_string(info.kv_dim) +
                      ";lossless=" + (info.lossless ? "1" : "0") +
                      ";tokens=" + std::to_string(info.tokens);
        spec.output_dim = info.elements;
        spec.owner_tag_value = kvguard::owner_tag(guard_owner(info.owner));
        spec.session_id = session_tag(info.owner);
        spec.nonce = 0;
        spec.rights = rights_to_mask(info.owner.rights);
        kvguard::GuardBlockSpec block;
        block.payload = qwire;
        block.wire_raw_len = info.raw_bytes;
        block.wire_enc_len = static_cast<uint32_t>(qwire.size());
        block.wire_dim = info.elements;
        block.wire_relative_error = info.rel_error;
        spec.blocks = {block};
        std::string detail;
        const kvguard::GuardCode gc = kvguard::build_envelope(spec, payload, &detail);
        if (gc != kvguard::GuardCode::Ok) {
            failure = status_with_reason(KvIntCode::GuardRejected, "RED:guard-rejected", detail);
            return false;
        }
        return true;
    }

    // --- block table / eviction ---------------------------------------------

    uint32_t remove_block_internal(const std::string & key, bool remove_storage) {
        auto it = blocks.find(key);
        if (it == blocks.end()) return 0;
        const BlockInfo info = it->second;
        if (remove_storage) {
            const IStatus rs = storage_remove(info.owner, key);
            if (!rs.ok() && rs.code != KvIntCode::NotFound) {
                st.store_errors++;
            }
        }
        live_raw -= std::min(live_raw, info.raw_bytes);
        live_quant -= std::min(live_quant, info.quant_wire_bytes);
        live_stored -= std::min(live_stored, info.stored_bytes);
        blocks.erase(it);
        st.blocks_removed++;
        return 1;
    }

    std::string find_lru_unpinned() const {
        std::string best_key;
        bool have = false;
        std::tuple<uint64_t, uint64_t, std::string> best;
        for (const auto & kv : blocks) {
            const BlockInfo & b = kv.second;
            if (b.pinned) continue;
            const auto cand = std::make_tuple(b.last_used_tick, b.created_tick, b.key);
            if (!have || cand < best) {
                have = true;
                best = cand;
                best_key = b.key;
            }
        }
        return best_key;
    }

    EvictResult evict_to(uint32_t target_blocks, uint64_t target_bytes,
                         bool count_global) {
        EvictResult res;
        while (blocks.size() > target_blocks || live_stored > target_bytes) {
            const std::string key = find_lru_unpinned();
            if (key.empty()) {
                res.status = kvint_status(KvIntCode::NotEvictable);
                break;
            }
            const uint64_t bytes = blocks[key].stored_bytes;
            remove_block_internal(key, true);
            res.evicted_blocks++;
            res.reclaimed_bytes += bytes;
            res.evicted_keys.push_back(key);
            if (count_global) {
                st.blocks_evicted++;
                st.bytes_evicted += bytes;
                st.evictions++;
            }
        }
        return res;
    }

    // Make room for a new block payload. Returns false with typed status when
    // the block cannot fit even after evicting every unpinned block.
    bool make_room_for(const std::string & key, uint64_t new_stored_bytes,
                       EvictResult & delta) {
        delta = EvictResult();
        if (new_stored_bytes > cfg.max_live_bytes || cfg.max_blocks == 0) {
            delta.status = kvint_status(KvIntCode::ByteBudget);
            return false;
        }
        if (blocks.find(key) != blocks.end()) {
            remove_block_internal(key, true);
        }
        while (blocks.size() >= cfg.max_blocks ||
               (live_stored > cfg.max_live_bytes - new_stored_bytes &&
                live_stored + new_stored_bytes > cfg.max_live_bytes)) {
            const std::string victim = find_lru_unpinned();
            if (victim.empty()) {
                delta.status = kvint_status(KvIntCode::NotEvictable);
                return false;
            }
            const uint64_t bytes = blocks[victim].stored_bytes;
            remove_block_internal(victim, true);
            delta.evicted_blocks++;
            delta.reclaimed_bytes += bytes;
            delta.evicted_keys.push_back(victim);
            st.blocks_evicted++;
            st.bytes_evicted += bytes;
            st.evictions++;
        }
        return true;
    }

    // --- codec selection -----------------------------------------------------

    struct Encoded {
        bool ok = false;
        bool lossless = false;
        bool fallback_used = false;
        std::vector<uint8_t> wire;
        kvquant::KvQuantStats stats;
        IStatus failure;
    };

    Encoded encode_block(const float * data, size_t n) const {
        Encoded enc;
        bool had_encode_error = false;
        bool saw_byte_budget = false;
        std::string last_encode_reason;
        if (!cfg.force_lossless) {
            std::vector<uint8_t> ladder;
            for (size_t i = 0; i < cfg.bit_ladder_len; ++i) {
                const uint8_t b = cfg.bit_ladder[i];
                if (b < 2 || b > 16) continue;
                if (std::find(ladder.begin(), ladder.end(), b) == ladder.end()) {
                    ladder.push_back(b);
                }
            }
            std::sort(ladder.begin(), ladder.end());
            for (const uint8_t bits : ladder) {
                kvquant::KvQuantConfig qc;
                qc.block_size = cfg.quant_block_size;
                qc.bits = bits;
                qc.mode = kvquant::KvQuantMode::Symmetric;
                qc.rotate = cfg.rotate;
                qc.lossless_raw = false;
                std::vector<uint8_t> wire;
                kvquant::KvQuantStats qs;
                const kvquant::KvQuantStatus es =
                    kvquant::kv_quant_encode(data, n, qc, wire, &qs);
                if (es != kvquant::KvQuantStatus::Ok) {
                    had_encode_error = true;
                    last_encode_reason = kvquant::kv_quant_status_reason(es);
                    continue;
                }
                if (!std::isfinite(qs.rel_frobenius_error) ||
                    qs.rel_frobenius_error > cfg.max_rel_error) {
                    continue;
                }
                if (cfg.block_wire_budget > 0 && wire.size() > cfg.block_wire_budget) {
                    saw_byte_budget = true;
                    continue;
                }
                enc.ok = true;
                enc.lossless = false;
                enc.fallback_used = false;
                enc.wire = std::move(wire);
                enc.stats = qs;
                return enc;
            }
        }
        if (cfg.force_lossless || cfg.lossless_fallback) {
            kvquant::KvQuantConfig qc;
            qc.block_size = cfg.quant_block_size;
            qc.bits = 8;
            qc.mode = kvquant::KvQuantMode::Symmetric;
            qc.rotate = false;
            qc.lossless_raw = true;
            std::vector<uint8_t> wire;
            kvquant::KvQuantStats qs;
            const kvquant::KvQuantStatus es =
                kvquant::kv_quant_encode(data, n, qc, wire, &qs);
            if (es != kvquant::KvQuantStatus::Ok) {
                const IStatus fail = status_with_reason(
                    KvIntCode::CodecError, "RED:codec-error",
                    had_encode_error ? last_encode_reason : kvquant::kv_quant_status_reason(es));
                enc.failure = fail;
                return enc;
            }
            if (cfg.block_wire_budget > 0 && wire.size() > cfg.block_wire_budget) {
                enc.failure = status_with_reason(KvIntCode::ByteBudget, "RED:byte-budget",
                                                 "lossless-wire-over-budget");
                return enc;
            }
            enc.ok = true;
            enc.lossless = true;
            enc.fallback_used = !cfg.force_lossless;
            enc.wire = std::move(wire);
            enc.stats = qs;
            return enc;
        }
        if (had_encode_error) {
            enc.failure = status_with_reason(KvIntCode::CodecError, "RED:codec-error",
                                             last_encode_reason);
        } else if (saw_byte_budget) {
            enc.failure = status_with_reason(KvIntCode::ByteBudget, "RED:byte-budget",
                                             "no-codec-within-byte-budget");
        } else {
            enc.failure = status_with_reason(KvIntCode::ErrorBudget, "RED:error-budget",
                                             "no-codec-within-error-budget");
        }
        return enc;
    }

    // --- load / verify / decode ---------------------------------------------

    LoadResult decode_payload(const Identity & id, const BlockInfo & meta,
                              const std::vector<uint8_t> & payload) {
        LoadResult lr;
        const std::string payload_sha = kvguard::sha256_hex(payload.data(), payload.size());
        if (payload_sha != meta.stored_sha256) {
            st.blocks_misses++;
            st.reject_tamper++;
            remove_block_internal(meta.key, true);
            lr.status = kvint_status(KvIntCode::Tamper, "stored-sha-mismatch");
            lr.rejected = true;
            return lr;
        }
        std::vector<uint8_t> qwire;
        if (guard) {
            kvguard::GuardContext ctx;
            ctx.owner = guard_owner(id);
            ctx.session_id = session_tag(id);
            ctx.granted_rights = rights_to_mask(id.rights);
            const kvguard::GuardResult gr = guard->inspect(payload, ctx);
            if (!gr.ok()) {
                st.blocks_misses++;
                st.reject_guard++;
                remove_block_internal(meta.key, true);
                lr.status = status_with_reason(KvIntCode::GuardRejected, gr.reason,
                                               "guard");
                lr.rejected = true;
                return lr;
            }
            if (gr.block_count != 1 || gr.codec_id != "kvquant.v1" ||
                gr.output_dim != meta.elements ||
                gr.output_bytes != static_cast<uint64_t>(meta.elements) * sizeof(float) ||
                gr.envelope_sha256 != meta.stored_sha256) {
                st.blocks_misses++;
                st.reject_tamper++;
                remove_block_internal(meta.key, true);
                lr.status = kvint_status(KvIntCode::Tamper, "guard-meta-mismatch");
                lr.rejected = true;
                return lr;
            }
            qwire = gr.blocks[0].payload;
        } else {
            qwire = payload;
        }
        const std::string qsha = kvguard::sha256_hex(qwire.data(), qwire.size());
        if (qsha != meta.quant_sha256) {
            st.blocks_misses++;
            st.reject_tamper++;
            remove_block_internal(meta.key, true);
            lr.status = kvint_status(KvIntCode::Tamper, "quant-sha-mismatch");
            lr.rejected = true;
            return lr;
        }
        std::vector<float> values;
        kvquant::KvQuantStats qs;
        const kvquant::KvQuantStatus ds =
            kvquant::kv_quant_decode(qwire.data(), qwire.size(), values, &qs);
        if (ds != kvquant::KvQuantStatus::Ok || values.size() != meta.elements) {
            st.blocks_misses++;
            st.reject_codec++;
            remove_block_internal(meta.key, true);
            lr.status = status_with_reason(KvIntCode::CodecError, "RED:codec-error",
                                           kvquant::kv_quant_status_reason(ds));
            lr.rejected = true;
            return lr;
        }
        lr.status = IStatus();
        lr.values = std::move(values);
        return lr;
    }

    LoadResult load_internal(const Identity & id, const std::string & key,
                             uint32_t exp_tokens, uint32_t exp_dim,
                             const std::string & chunk_digest, bool allow_rehydrate) {
        LoadResult lr;
        auto it = blocks.find(key);
        if (it != blocks.end()) {
            lr.metadata_present = true;
            BlockInfo & meta = it->second;
            if (meta.owner != id) {
                st.blocks_misses++;
                lr.rejected = true;
                lr.status = status_with_reason(KvIntCode::RightsDenied, "RED:rights-denied",
                                               "owner-mismatch");
                return lr;
            }
            if (meta.owner.rights != id.rights) {
                st.blocks_misses++;
                lr.rejected = true;
                lr.status = status_with_reason(KvIntCode::RightsDenied, "RED:rights-denied",
                                               "rights-mismatch");
                return lr;
            }
            if (cfg.block_ttl_ticks > 0 && tick >= meta.expires_tick) {
                st.blocks_misses++;
                st.blocks_expired++;
                st.reject_expired++;
                remove_block_internal(key, true);
                lr.expired = true;
                lr.rejected = true;
                lr.status = kvint_status(KvIntCode::Expired);
                return lr;
            }
            std::vector<uint8_t> payload;
            const IStatus gs = storage_get(id, key, payload);
            if (!gs.ok()) {
                st.blocks_misses++;
                if (gs.code == KvIntCode::NotFound) st.reject_missing++;
                else if (gs.code == KvIntCode::Tamper) st.reject_tamper++;
                else if (gs.code == KvIntCode::RightsDenied) st.reject_guard++;
                else st.store_errors++;
                remove_block_internal(key, gs.code != KvIntCode::Tamper);
                lr.rejected = true;
                lr.status = gs;
                return lr;
            }
            const BlockInfo snapshot = meta;
            lr = decode_payload(id, snapshot, payload);
            if (!lr.status.ok()) return lr;
            if (lr.values.size() != static_cast<size_t>(meta.tokens) * meta.kv_dim) {
                st.blocks_misses++;
                st.reject_codec++;
                remove_block_internal(key, true);
                lr.status = status_with_reason(KvIntCode::CodecError, "RED:codec-error",
                                               "decoded-size-mismatch");
                lr.rejected = true;
                lr.values.clear();
                return lr;
            }
            meta.hits++;
            meta.last_used_tick = tick;
            st.blocks_hits++;
            lr.info = meta;
            return lr;
        }

        // Metadata absent: persistent store may still hold a verified block
        // from a previous process. Rehydrate metadata from guard + quant wire.
        if (allow_rehydrate && !cfg.root_dir.empty()) {
            std::vector<uint8_t> payload;
            const IStatus gs = storage_get(id, key, payload);
            if (!gs.ok()) {
                st.blocks_misses++;
                if (gs.code != KvIntCode::NotFound) {
                    lr.rejected = true;
                    lr.status = gs;
                } else {
                    lr.status = kvint_status(KvIntCode::NotFound);
                }
                return lr;
            }
            const uint64_t elements64 = static_cast<uint64_t>(exp_tokens) * exp_dim;
            if (exp_tokens == 0 || exp_dim == 0 ||
                elements64 > std::numeric_limits<uint32_t>::max()) {
                st.blocks_misses++;
                lr.rejected = true;
                lr.status = kvint_status(KvIntCode::InvalidArgument, "rehydrate-shape");
                return lr;
            }
            const uint32_t elements = static_cast<uint32_t>(elements64);
            std::vector<uint8_t> qwire;
            double rel_error = 0.0;
            if (guard) {
                kvguard::GuardContext ctx;
                ctx.owner = guard_owner(id);
                ctx.session_id = session_tag(id);
                ctx.granted_rights = rights_to_mask(id.rights);
                const kvguard::GuardResult gr = guard->inspect(payload, ctx);
                if (!gr.ok()) {
                    st.blocks_misses++;
                    st.reject_guard++;
                    lr.rejected = true;
                    lr.metadata_present = true;
                    lr.status = status_with_reason(KvIntCode::GuardRejected, gr.reason,
                                                   "rehydrate-guard");
                    return lr;
                }
                if (gr.block_count != 1 || gr.codec_id != "kvquant.v1" ||
                    gr.output_dim != elements ||
                    gr.output_bytes != static_cast<uint64_t>(elements) * sizeof(float) ||
                    gr.max_relative_error > cfg.max_rel_error) {
                    st.blocks_misses++;
                    st.reject_guard++;
                    lr.rejected = true;
                    lr.metadata_present = true;
                    lr.status = status_with_reason(KvIntCode::GuardRejected,
                                                   "RED:guard-rejected", "rehydrate-meta");
                    return lr;
                }
                rel_error = gr.max_relative_error;
                qwire = gr.blocks[0].payload;
            } else {
                qwire = payload;
            }
            std::vector<float> values;
            kvquant::KvQuantStats qs;
            const kvquant::KvQuantStatus ds =
                kvquant::kv_quant_decode(qwire.data(), qwire.size(), values, &qs);
            if (ds != kvquant::KvQuantStatus::Ok || values.size() != elements) {
                st.blocks_misses++;
                st.reject_codec++;
                lr.rejected = true;
                lr.metadata_present = true;
                lr.status = status_with_reason(KvIntCode::CodecError, "RED:codec-error",
                                               kvquant::kv_quant_status_reason(ds));
                return lr;
            }
            BlockInfo meta;
            meta.key = key;
            meta.chunk_digest = chunk_digest;
            meta.owner = id;
            meta.tokens = exp_tokens;
            meta.kv_dim = exp_dim;
            meta.elements = elements;
            meta.bits = qs.bits_used;
            meta.lossless = qs.lossless;
            meta.rotated = qs.rotated;
            meta.pinned = false;
            meta.hits = 1;
            meta.created_tick = tick;
            meta.last_used_tick = tick;
            if (cfg.block_ttl_ticks > 0) {
                meta.expires_tick = (std::numeric_limits<uint64_t>::max() - tick <
                                     cfg.block_ttl_ticks)
                                        ? std::numeric_limits<uint64_t>::max()
                                        : tick + cfg.block_ttl_ticks;
            }
            meta.raw_bytes = static_cast<uint64_t>(elements) * sizeof(float);
            meta.quant_wire_bytes = qwire.size();
            meta.stored_bytes = payload.size();
            meta.rel_error = rel_error;
            meta.quant_sha256 = kvguard::sha256_hex(qwire.data(), qwire.size());
            meta.stored_sha256 = kvguard::sha256_hex(payload.data(), payload.size());

            EvictResult delta;
            if (make_room_for(key, payload.size(), delta)) {
                blocks[key] = meta;
                live_raw += meta.raw_bytes;
                live_quant += meta.quant_wire_bytes;
                live_stored += meta.stored_bytes;
                st.peak_live_blocks = std::max<uint64_t>(st.peak_live_blocks, blocks.size());
                st.peak_live_stored_bytes =
                    std::max<uint64_t>(st.peak_live_stored_bytes, live_stored);
            }
            st.blocks_hits++;
            lr.status = IStatus();
            lr.values = std::move(values);
            lr.info = meta;
            return lr;
        }

        st.blocks_misses++;
        lr.status = kvint_status(KvIntCode::NotFound);
        return lr;
    }

    // --- canonical state / receipt ------------------------------------------

    Stats make_stats() const {
        Stats out = st;
        out.live_blocks = static_cast<uint32_t>(blocks.size());
        out.live_raw_bytes = live_raw;
        out.live_quant_wire_bytes = live_quant;
        out.live_stored_bytes = live_stored;
        uint64_t pinned = 0;
        for (const auto & kv : blocks) {
            if (kv.second.pinned) ++pinned;
        }
        out.blocks_pinned = pinned;
        out.live_compression_ratio =
            live_raw == 0 ? 1.0
                          : static_cast<double>(live_quant) / static_cast<double>(live_raw);
        out.live_storage_ratio =
            live_raw == 0 ? 1.0
                          : static_cast<double>(live_stored) / static_cast<double>(live_raw);
        return out;
    }

    std::string canonical_state() const {
        std::string s = "kvint.state.v1\n";
        s += "tick=" + std::to_string(tick) + "\n";
        s += "live_blocks=" + std::to_string(blocks.size()) + "\n";
        for (const auto & kv : blocks) {
            const BlockInfo & b = kv.second;
            s += "block=" + b.key;
            s += "|chunk=" + b.chunk_digest;
            s += "|owner=" + b.owner.canonical() + "/" + b.owner.rights;
            s += "|tokens=" + std::to_string(b.tokens);
            s += "|dim=" + std::to_string(b.kv_dim);
            s += "|elements=" + std::to_string(b.elements);
            s += "|bits=" + std::to_string(b.bits);
            s += "|lossless=" + std::string(b.lossless ? "1" : "0");
            s += "|rotated=" + std::string(b.rotated ? "1" : "0");
            s += "|pinned=" + std::string(b.pinned ? "1" : "0");
            s += "|hits=" + std::to_string(b.hits);
            s += "|created=" + std::to_string(b.created_tick);
            s += "|used=" + std::to_string(b.last_used_tick);
            s += "|expires=" + std::to_string(b.expires_tick);
            s += "|raw=" + std::to_string(b.raw_bytes);
            s += "|quant=" + std::to_string(b.quant_wire_bytes);
            s += "|stored=" + std::to_string(b.stored_bytes);
            s += "|err=" + fmt_double(b.rel_error);
            s += "|qsha=" + b.quant_sha256;
            s += "|ssha=" + b.stored_sha256;
            s += "\n";
        }
        s += "sessions=" + std::to_string(sessions.size()) + "\n";
        for (const auto & kv : sessions) {
            const SessionRec & r = kv.second;
            s += "session=" + std::to_string(r.id);
            s += "|owner=" + r.identity.canonical() + "/" + r.identity.rights;
            s += "|quota=" + std::to_string(r.quota_bytes);
            s += "\n";
        }
        return s;
    }

    Receipt make_receipt() const {
        Receipt r;
        const Stats sm = make_stats();
        r.prompts = sm.prompts;
        r.open_sessions = sessions.size();
        r.live_blocks = blocks.size();
        r.live_raw_bytes = live_raw;
        r.live_stored_bytes = live_stored;
        r.hits = sm.blocks_hits;
        r.misses = sm.blocks_misses;
        r.recomputes = sm.recomputes;
        r.evictions = sm.evictions;
        r.state_canonical = canonical_state();
        r.state_digest = kvguard::sha256_hex(r.state_canonical.data(),
                                             r.state_canonical.size());
        std::string s = "kvint.receipt.v1\n";
        s += "prompts=" + std::to_string(r.prompts) + "\n";
        s += "open_sessions=" + std::to_string(r.open_sessions) + "\n";
        s += "live_blocks=" + std::to_string(r.live_blocks) + "\n";
        s += "live_raw_bytes=" + std::to_string(r.live_raw_bytes) + "\n";
        s += "live_stored_bytes=" + std::to_string(r.live_stored_bytes) + "\n";
        s += "hits=" + std::to_string(r.hits) + "\n";
        s += "misses=" + std::to_string(r.misses) + "\n";
        s += "recomputes=" + std::to_string(r.recomputes) + "\n";
        s += "evictions=" + std::to_string(r.evictions) + "\n";
        s += "stats_sha=" + sm.sha256() + "\n";
        s += "state_digest=" + r.state_digest + "\n";
        s += "tree_digest=" + (tree ? tree->canonical_digest() : std::string("-")) + "\n";
        s += "store_state_digest=" +
             (store ? store->state_digest() : std::string("memory")) + "\n";
        r.receipt_canonical = s;
        r.receipt_sha256 = kvguard::sha256_hex(s.data(), s.size());
        return r;
    }

    std::string make_prompt_receipt(const Identity & id, uint64_t session_id,
                                    const PromptResult & out) const {
        std::string s = "kvint.prompt.v1\n";
        s += "status=" + out.status.reason + "\n";
        s += "tenant=" + id.tenant + "\n";
        s += "session=" + std::to_string(session_id) + "\n";
        s += "tokens_total=" + std::to_string(out.tokens_total) + "\n";
        s += "kv_dim=" + std::to_string(out.kv_dim) + "\n";
        s += "chunks_total=" + std::to_string(out.chunks_total) + "\n";
        s += "chunks_reused=" + std::to_string(out.chunks_reused) + "\n";
        s += "chunks_computed=" + std::to_string(out.chunks_computed) + "\n";
        s += "chunks_failed_store=" + std::to_string(out.chunks_failed_store) + "\n";
        s += "tree_matched_chunks=" + std::to_string(out.tree_matched_chunks) + "\n";
        s += "tokens_reused=" + std::to_string(out.tokens_reused) + "\n";
        s += "tokens_computed=" + std::to_string(out.tokens_computed) + "\n";
        s += "raw_bytes_total=" + std::to_string(out.raw_bytes_total) + "\n";
        s += "prefill_bytes_saved=" + std::to_string(out.prefill_bytes_saved) + "\n";
        s += "prefill_wire_bytes_written=" +
             std::to_string(out.prefill_wire_bytes_written) + "\n";
        s += "prefill_stored_bytes_written=" +
             std::to_string(out.prefill_stored_bytes_written) + "\n";
        s += "max_rel_error=" + fmt_double(out.max_rel_error) + "\n";
        s += "blocks_evicted=" + std::to_string(out.blocks_evicted) + "\n";
        s += "bytes_evicted=" + std::to_string(out.bytes_evicted) + "\n";
        s += "rejections=";
        for (size_t i = 0; i < out.rejections.size(); ++i) {
            if (i != 0) s += ",";
            s += out.rejections[i];
        }
        s += "\n";
        s += "chunks=";
        for (size_t i = 0; i < out.chunk_digests.size(); ++i) {
            if (i != 0) s += ",";
            s += out.chunk_digests[i];
            s += ":";
            s += (i < out.reused_chunk_flags.size() && out.reused_chunk_flags[i]) ? "1" : "0";
            s += ":";
            s += (i < out.block_keys.size()) ? out.block_keys[i] : std::string();
        }
        s += "\n";
        return s;
    }

    // --- session lookup ------------------------------------------------------

    const SessionRec * find_session(uint64_t session_id) const {
        auto it = sessions.find(session_id);
        return it == sessions.end() ? nullptr : &it->second;
    }
};

// -----------------------------------------------------------------------------
// Constructors / lifecycle
// -----------------------------------------------------------------------------

IntegratedKvCache::IntegratedKvCache(const ManagerConfig & cfg)
    : impl_(new Impl()) {
    impl_->cfg = cfg;
    const IStatus v = manager_config_valid(cfg);
    if (!v.ok()) {
        impl_->open_st = v;
        return;
    }
    prefix::TreeConfig tc;
    tc.chunk_tokens = cfg.chunk_tokens;
    tc.max_bytes = cfg.tree_max_bytes;
    tc.max_nodes = cfg.tree_max_nodes;
    tc.max_depth = cfg.tree_max_depth;
    tc.max_sessions = cfg.max_sessions;
    tc.allow_content_addressed_sharing = true;
    tc.auto_evict = cfg.tree_auto_evict;
    tc.eviction = prefix::EvictionPolicy::Lru;
    const prefix::PrefixOutcome pv = prefix::prefix_tree_config_valid(tc);
    if (!pv.ok()) {
        impl_->open_st = status_with_reason(KvIntCode::InvalidConfig, pv.reason, "tree-config");
        return;
    }
    impl_->tree.reset(new prefix::PromptPrefixTree(tc));
    const prefix::PrefixOutcome ts = impl_->tree->config_status();
    if (!ts.ok()) {
        impl_->open_st = from_prefix_outcome(ts);
        impl_->tree.reset();
        return;
    }
    if (cfg.enable_guard) {
        kvguard::GuardPolicy gp;
        gp.allowed_codecs = {"kvquant.v1"};
        gp.limits.max_envelope_bytes = 64ull << 20;
        gp.limits.max_output_bytes = 64ull << 20;
        gp.limits.max_expansion_ratio = 1024;
        gp.limits.max_output_dim = 1ull << 24;
        gp.limits.max_output_count = 1ull << 24;
        gp.limits.max_blocks = 8;
        gp.limits.max_codec_id_len = 64;
        gp.limits.max_config_bytes = 512;
        gp.limits.max_relative_error = cfg.max_rel_error;
        gp.required_rights = kvguard::kRightRead | kvguard::kRightDecode;
        gp.require_owner_match = true;
        gp.enforce_replay = false;
        gp.enforce_duplicate = false;
        gp.max_replay_entries = 0;
        gp.max_quarantine_entries = 64;
        impl_->guard.reset(new kvguard::KvCodecGuard(gp));
    }
    if (!cfg.root_dir.empty()) {
        kv_cache_store::Config sc;
        sc.root_dir = cfg.root_dir;
        sc.max_file_bytes = std::max<uint64_t>(cfg.store_max_file_bytes, 1ull << 20);
        sc.max_payload_bytes = cfg.store_max_payload_bytes;
        sc.quota_bytes = cfg.store_quota_bytes;
        sc.session_quota_bytes = cfg.store_session_quota_bytes;
        sc.max_blocks = cfg.store_max_blocks;
        sc.max_key_bytes = 256;
        sc.max_tag_bytes = 128;
        sc.max_retained_refs = 65535;
        sc.reject_secrets = true;
        sc.fsync_on_append = cfg.store_fsync_on_append;
        sc.persist_index = cfg.store_persist_index;
        kv_cache_store::OpenOptions opts;
        opts.repair_torn_tail = true;
        opts.strict_index = false;
        kv_cache_store::OpenResult ores = kv_cache_store::KvCacheStore::open(sc, opts, nullptr);
        if (!ores.status.ok()) {
            impl_->open_st = from_store_status(ores.status);
            impl_->tree.reset();
            return;
        }
        impl_->store = std::move(ores.store);
    }
    impl_->opened = true;
    impl_->open_st = IStatus();
}

IntegratedKvCache::~IntegratedKvCache() {
    if (impl_ && impl_->store) {
        (void)impl_->store->close();
    }
}

IntegratedKvCache::IntegratedKvCache(IntegratedKvCache && other) noexcept = default;
IntegratedKvCache & IntegratedKvCache::operator=(IntegratedKvCache && other) noexcept = default;

IStatus IntegratedKvCache::open_status() const {
    return impl_ ? impl_->open_st : kvint_status(KvIntCode::Closed);
}

bool IntegratedKvCache::is_open() const {
    return impl_ && impl_->opened;
}

const ManagerConfig & IntegratedKvCache::config() const {
    return impl_->cfg;
}

IStatus IntegratedKvCache::close() {
    if (!impl_ || !impl_->opened) return kvint_status(KvIntCode::Closed);
    if (impl_->store) {
        const kv_cache_store::Status s = impl_->store->close();
        if (!s.ok()) {
            impl_->open_st = from_store_status(s);
            return impl_->open_st;
        }
    }
    impl_->opened = false;
    impl_->tree.reset();
    return IStatus();
}

// -----------------------------------------------------------------------------
// Sessions
// -----------------------------------------------------------------------------

IStatus IntegratedKvCache::open_session(const Identity & identity, uint64_t quota_bytes,
                                        uint64_t & session_id) {
    session_id = 0;
    if (!impl_ || !impl_->opened) return kvint_status(KvIntCode::Closed);
    std::string why;
    if (!identity.valid(&why)) {
        if (why == "rights-denied") {
            return status_with_reason(KvIntCode::RightsDenied, "RED:rights-denied",
                                      "unknown-rights");
        }
        return status_with_reason(KvIntCode::InvalidOwner, "RED:invalid-owner", why);
    }
    prefix::OwnerKey ok;
    ok.tenant = identity.tenant;
    ok.session = identity.session;
    uint64_t sid = 0;
    const prefix::PrefixOutcome po = impl_->tree->open_session(ok, quota_bytes, sid);
    if (!po.ok()) {
        IStatus mapped = from_prefix_outcome(po);
        if (po.code == prefix::PrefixCode::DuplicateSession) {
            mapped = status_with_reason(KvIntCode::DuplicateSession, po.reason, "prefix");
        }
        return mapped;
    }
    Impl::SessionRec rec;
    rec.id = sid;
    rec.identity = identity;
    rec.quota_bytes = quota_bytes;
    impl_->sessions.emplace(sid, std::move(rec));
    impl_->st.sessions_opened++;
    session_id = sid;
    return IStatus();
}

IStatus IntegratedKvCache::close_session(uint64_t session_id) {
    if (!impl_ || !impl_->opened) return kvint_status(KvIntCode::Closed);
    auto it = impl_->sessions.find(session_id);
    if (it == impl_->sessions.end()) return kvint_status(KvIntCode::SessionClosed);
    const prefix::PrefixOutcome po = impl_->tree->close_session(session_id);
    if (!po.ok()) return from_prefix_outcome(po);
    impl_->sessions.erase(it);
    impl_->st.sessions_closed++;
    return IStatus();
}

// -----------------------------------------------------------------------------
// Prompt processing
// -----------------------------------------------------------------------------

IStatus IntegratedKvCache::process_prompt(uint64_t session_id,
                                          const std::vector<int32_t> & tokens,
                                          const std::vector<float> & kv, uint32_t kv_dim,
                                          PromptResult & out) {
    out = PromptResult();
    if (!impl_ || !impl_->opened) {
        out.status = kvint_status(KvIntCode::Closed);
        return out.status;
    }
    const Impl::SessionRec * sess = impl_->find_session(session_id);
    if (sess == nullptr) {
        out.status = kvint_status(KvIntCode::SessionClosed);
        return out.status;
    }
    if (tokens.empty()) {
        out.status = kvint_status(KvIntCode::EmptyPrompt);
        return out.status;
    }
    if (kv_dim == 0 || kv_dim > kKvIntMaxKvDim) {
        out.status = kvint_status(KvIntCode::InvalidArgument, "kv-dim");
        return out.status;
    }
    if (tokens.size() > prefix::kPrefixMaxTokens) {
        out.status = kvint_status(KvIntCode::Oversize, "tokens");
        return out.status;
    }
    const uint64_t expected_kv = static_cast<uint64_t>(tokens.size()) * kv_dim;
    if (expected_kv > std::numeric_limits<size_t>::max() ||
        kv.size() != static_cast<size_t>(expected_kv)) {
        out.status = kvint_status(KvIntCode::InvalidArgument, "kv-size");
        return out.status;
    }

    const Identity id = sess->identity;
    const uint64_t tick_before = impl_->tick;
    (void)tick_before;
    impl_->tick++;

    const prefix::MatchResult mr =
        impl_->tree->lookup(session_id, tokens.data(), tokens.size());
    if (!mr.outcome.ok()) {
        out.status = from_prefix_outcome(mr.outcome);
        return out.status;
    }
    out.tree_matched_chunks = mr.matched_chunks;

    const std::vector<Impl::ChunkRef> chunks = impl_->chunkify(tokens);
    if (chunks.size() > kKvIntMaxChunks) {
        out.status = kvint_status(KvIntCode::Oversize, "chunks");
        return out.status;
    }

    out.tokens_total = static_cast<uint32_t>(tokens.size());
    out.kv_dim = kv_dim;
    out.chunks_total = static_cast<uint32_t>(chunks.size());
    out.raw_bytes_total = static_cast<uint64_t>(kv.size()) * sizeof(float);
    out.kv_out.assign(tokens.size() * static_cast<size_t>(kv_dim), 0.0f);
    out.reused_chunk_flags.assign(chunks.size(), 0);
    out.chunk_digests.reserve(chunks.size());
    out.block_keys.reserve(chunks.size());

    impl_->st.prompts++;
    impl_->st.tokens_seen += tokens.size();
    impl_->st.chunks_seen += chunks.size();

    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        const Impl::ChunkRef & chunk = chunks[ci];
        const size_t elems = chunk.length * static_cast<size_t>(kv_dim);
        const uint64_t raw_bytes = static_cast<uint64_t>(elems) * sizeof(float);
        const std::string key = make_block_key(id, chunk.digest_hex, kv_dim);
        out.chunk_digests.push_back(chunk.digest_hex);
        out.block_keys.push_back(key);

        LoadResult lr = impl_->load_internal(id, key, static_cast<uint32_t>(chunk.length),
                                             kv_dim, chunk.digest_hex, true);
        bool load_ok = lr.status.ok() && lr.values.size() == elems;
        if (lr.status.ok() && lr.values.size() != elems) {
            impl_->st.blocks_misses++;
            impl_->st.reject_codec++;
            lr.status = status_with_reason(KvIntCode::CodecError, "RED:codec-error",
                                           "decoded-size-mismatch");
            lr.rejected = true;
            impl_->remove_block_internal(key, true);
        }
        if (load_ok) {
            const size_t off = chunk.offset * static_cast<size_t>(kv_dim);
            std::copy(lr.values.begin(), lr.values.end(), out.kv_out.begin() + off);
            out.reused_chunk_flags[ci] = 1;
            out.chunks_reused++;
            out.tokens_reused += static_cast<uint32_t>(chunk.length);
            out.prefill_bytes_saved += raw_bytes;
            out.max_rel_error = std::max(out.max_rel_error, lr.info.rel_error);
            impl_->st.chunks_reused++;
            impl_->st.tokens_reused += chunk.length;
            impl_->st.prefill_bytes_saved += raw_bytes;
            impl_->st.bytes_reused += raw_bytes;
            continue;
        }

        bool rejected_cached = lr.metadata_present || lr.expired ||
                               lr.status.code != KvIntCode::NotFound ||
                               ci < mr.matched_chunks;
        if (lr.status.code == KvIntCode::NotFound && ci < mr.matched_chunks &&
            !lr.metadata_present && !lr.expired) {
            impl_->st.reject_missing++;
        }
        if (rejected_cached) {
            impl_->st.recomputes++;
            out.rejections.push_back(lr.status.reason.empty()
                                         ? std::string(kvint_code_reason(lr.status.code))
                                         : lr.status.reason);
        } else if (lr.status.code != KvIntCode::NotFound) {
            out.rejections.push_back(lr.status.reason);
        }

        out.chunks_computed++;
        out.tokens_computed += static_cast<uint32_t>(chunk.length);
        impl_->st.chunks_computed++;
        impl_->st.tokens_computed += chunk.length;

        const size_t src_off = chunk.offset * static_cast<size_t>(kv_dim);
        std::copy(kv.begin() + static_cast<std::ptrdiff_t>(src_off),
                  kv.begin() + static_cast<std::ptrdiff_t>(src_off + elems),
                  out.kv_out.begin() + static_cast<std::ptrdiff_t>(src_off));

        IStatus hist_fail;
        bool stored = false;
        if (elems > std::numeric_limits<uint32_t>::max() || raw_bytes > 0xffffffffull ||
            chunk.length > std::numeric_limits<uint32_t>::max()) {
            hist_fail = kvint_status(KvIntCode::Oversize, "block-shape");
            impl_->st.reject_budget++;
        } else if (impl_->cfg.max_block_raw_bytes > 0 &&
                   raw_bytes > impl_->cfg.max_block_raw_bytes) {
            hist_fail = status_with_reason(KvIntCode::ByteBudget, "RED:byte-budget",
                                           "block-raw-cap");
            impl_->st.reject_budget++;
        } else {
            const Impl::Encoded enc = impl_->encode_block(kv.data() + src_off, elems);
            if (!enc.ok) {
                hist_fail = enc.failure;
                if (hist_fail.code == KvIntCode::CodecError) impl_->st.reject_codec++;
                else if (hist_fail.code == KvIntCode::ByteBudget ||
                         hist_fail.code == KvIntCode::ErrorBudget) impl_->st.reject_budget++;
            } else {
                if (enc.fallback_used) impl_->st.lossless_fallbacks++;
                BlockInfo info = impl_->make_info(
                    id, key, chunk.digest_hex, static_cast<uint32_t>(chunk.length), kv_dim,
                    static_cast<uint32_t>(elems), enc.stats, enc.lossless, enc.wire,
                    std::vector<uint8_t>(), enc.stats.rel_frobenius_error, enc.fallback_used);
                std::vector<uint8_t> payload;
                bool payload_ok = true;
                if (impl_->guard) {
                    payload_ok = impl_->build_guard_payload(info, enc.wire, payload, hist_fail);
                } else {
                    payload = enc.wire;
                }
                if (payload_ok) {
                    info.stored_bytes = payload.size();
                    info.stored_sha256 =
                        kvguard::sha256_hex(payload.data(), payload.size());
                    EvictResult delta;
                    if (!impl_->make_room_for(key, payload.size(), delta)) {
                        hist_fail = delta.status;
                        impl_->st.reject_budget++;
                        out.blocks_evicted += delta.evicted_blocks;
                        out.bytes_evicted += delta.reclaimed_bytes;
                    } else {
                        out.blocks_evicted += delta.evicted_blocks;
                        out.bytes_evicted += delta.reclaimed_bytes;
                        const IStatus ps = impl_->storage_put(id, key, payload);
                        if (!ps.ok()) {
                            impl_->st.store_errors++;
                            hist_fail = ps;
                        } else {
                            impl_->blocks.emplace(key, info);
                            impl_->live_raw += info.raw_bytes;
                            impl_->live_quant += info.quant_wire_bytes;
                            impl_->live_stored += info.stored_bytes;
                            impl_->st.peak_live_blocks = std::max<uint64_t>(
                                impl_->st.peak_live_blocks, impl_->blocks.size());
                            impl_->st.peak_live_stored_bytes = std::max<uint64_t>(
                                impl_->st.peak_live_stored_bytes, impl_->live_stored);
                            impl_->st.blocks_stored++;
                            impl_->st.bytes_stored_written += payload.size();
                            impl_->st.wire_bytes_written += enc.wire.size();
                            impl_->st.raw_bytes_written += raw_bytes;
                            out.prefill_wire_bytes_written += enc.wire.size();
                            out.prefill_stored_bytes_written += payload.size();
                            out.max_rel_error =
                                std::max(out.max_rel_error, info.rel_error);
                            stored = true;
                        }
                    }
                } else {
                    impl_->st.reject_guard++;
                }
            }
        }
        if (!stored) {
            out.chunks_failed_store++;
            impl_->st.recompute_without_store++;
            out.rejections.push_back(hist_fail.reason.empty()
                                         ? std::string(kvint_code_reason(hist_fail.code))
                                         : hist_fail.reason);
        }
    }

    prefix::InsertResult ir;
    const prefix::PrefixOutcome io =
        impl_->tree->insert(session_id, tokens.data(), tokens.size(), &ir);
    if (!io.ok()) {
        out.status = from_prefix_outcome(io);
        return out.status;
    }
    out.status = IStatus();
    out.receipt_canonical = impl_->make_prompt_receipt(id, session_id, out);
    out.receipt_sha256 =
        kvguard::sha256_hex(out.receipt_canonical.data(), out.receipt_canonical.size());
    return out.status;
}

// -----------------------------------------------------------------------------
// Direct block operations
// -----------------------------------------------------------------------------

IStatus IntegratedKvCache::load_block(uint64_t session_id, const std::string & block_key,
                                      std::vector<float> & values_out,
                                      LoadResult * detail) {
    values_out.clear();
    LoadResult local;
    if (!impl_ || !impl_->opened) {
        local.status = kvint_status(KvIntCode::Closed);
        if (detail != nullptr) *detail = local;
        return local.status;
    }
    const Impl::SessionRec * sess = impl_->find_session(session_id);
    if (sess == nullptr) {
        local.status = kvint_status(KvIntCode::SessionClosed);
        if (detail != nullptr) *detail = local;
        return local.status;
    }
    local = impl_->load_internal(sess->identity, block_key, 0, 0, std::string(), false);
    values_out = local.values;
    if (detail != nullptr) *detail = local;
    return local.status;
}

IStatus IntegratedKvCache::pin_block(uint64_t session_id, const std::string & block_key,
                                     bool pinned) {
    if (!impl_ || !impl_->opened) return kvint_status(KvIntCode::Closed);
    const Impl::SessionRec * sess = impl_->find_session(session_id);
    if (sess == nullptr) return kvint_status(KvIntCode::SessionClosed);
    auto it = impl_->blocks.find(block_key);
    if (it == impl_->blocks.end()) return kvint_status(KvIntCode::NotFound);
    if (it->second.owner != sess->identity) {
        return status_with_reason(KvIntCode::RightsDenied, "RED:rights-denied",
                                  "pin-owner-mismatch");
    }
    it->second.pinned = pinned;
    return IStatus();
}

IStatus IntegratedKvCache::remove_block(uint64_t session_id, const std::string & block_key) {
    if (!impl_ || !impl_->opened) return kvint_status(KvIntCode::Closed);
    const Impl::SessionRec * sess = impl_->find_session(session_id);
    if (sess == nullptr) return kvint_status(KvIntCode::SessionClosed);
    auto it = impl_->blocks.find(block_key);
    if (it == impl_->blocks.end()) return kvint_status(KvIntCode::NotFound);
    if (it->second.owner != sess->identity) {
        return status_with_reason(KvIntCode::RightsDenied, "RED:rights-denied",
                                  "remove-owner-mismatch");
    }
    impl_->remove_block_internal(block_key, true);
    return IStatus();
}

IStatus IntegratedKvCache::block_info(uint64_t session_id, const std::string & block_key,
                                      BlockInfo & out) const {
    if (!impl_ || !impl_->opened) return kvint_status(KvIntCode::Closed);
    const Impl::SessionRec * sess = impl_->find_session(session_id);
    if (sess == nullptr) return kvint_status(KvIntCode::SessionClosed);
    auto it = impl_->blocks.find(block_key);
    if (it == impl_->blocks.end()) return kvint_status(KvIntCode::NotFound);
    if (it->second.owner != sess->identity) {
        return status_with_reason(KvIntCode::RightsDenied, "RED:rights-denied",
                                  "info-owner-mismatch");
    }
    out = it->second;
    return IStatus();
}

IStatus IntegratedKvCache::list_blocks(uint64_t session_id, std::vector<BlockInfo> & out) const {
    out.clear();
    if (!impl_ || !impl_->opened) return kvint_status(KvIntCode::Closed);
    const Impl::SessionRec * sess = impl_->find_session(session_id);
    if (sess == nullptr) return kvint_status(KvIntCode::SessionClosed);
    for (const auto & kv : impl_->blocks) {
        if (kv.second.owner == sess->identity) out.push_back(kv.second);
    }
    return IStatus();
}

EvictResult IntegratedKvCache::evict(uint32_t target_blocks, uint64_t target_bytes) {
    if (!impl_ || !impl_->opened) {
        EvictResult r;
        r.status = kvint_status(KvIntCode::Closed);
        return r;
    }
    return impl_->evict_to(target_blocks, target_bytes, true);
}

// -----------------------------------------------------------------------------
// Clock / stats / receipts / audit seam
// -----------------------------------------------------------------------------

void IntegratedKvCache::advance_ticks(uint64_t n) {
    if (!impl_) return;
    if (std::numeric_limits<uint64_t>::max() - impl_->tick < n) {
        impl_->tick = std::numeric_limits<uint64_t>::max();
    } else {
        impl_->tick += n;
    }
}

uint64_t IntegratedKvCache::current_tick() const {
    return impl_ ? impl_->tick : 0;
}

Stats IntegratedKvCache::stats() const {
    if (!impl_) return Stats();
    return impl_->make_stats();
}

Receipt IntegratedKvCache::receipt() const {
    if (!impl_) {
        Receipt r;
        r.receipt_sha256 = kvguard::sha256_hex("", 0);
        return r;
    }
    return impl_->make_receipt();
}

std::string IntegratedKvCache::canonical_state() const {
    return impl_ ? impl_->canonical_state() : std::string();
}

std::string IntegratedKvCache::canonical_digest() const {
    const std::string s = canonical_state();
    return kvguard::sha256_hex(s.data(), s.size());
}

IStatus IntegratedKvCache::inject_block_mutation(uint64_t session_id,
                                                 const std::string & block_key,
                                                 uint32_t mode) {
    if (!impl_ || !impl_->opened) return kvint_status(KvIntCode::Closed);
    if (!impl_->cfg.allow_fault_injection) {
        return kvint_status(KvIntCode::FaultInjectionDisabled);
    }
    if (mode > 1) return kvint_status(KvIntCode::InvalidArgument, "mode");
    const Impl::SessionRec * sess = impl_->find_session(session_id);
    if (sess == nullptr) return kvint_status(KvIntCode::SessionClosed);
    auto it = impl_->blocks.find(block_key);
    if (it == impl_->blocks.end()) return kvint_status(KvIntCode::NotFound);
    if (it->second.owner != sess->identity) {
        return status_with_reason(KvIntCode::RightsDenied, "RED:rights-denied",
                                  "inject-owner-mismatch");
    }
    std::vector<uint8_t> payload;
    const IStatus gs = impl_->storage_get(sess->identity, block_key, payload);
    if (!gs.ok()) return gs;
    if (payload.empty()) return kvint_status(KvIntCode::InvalidArgument, "empty-payload");
    payload.back() = static_cast<uint8_t>(payload.back() ^ 0x01u);
    const IStatus ps = impl_->storage_put(sess->identity, block_key, payload);
    if (!ps.ok()) return ps;
    if (mode == 1) {
        it->second.stored_sha256 = kvguard::sha256_hex(payload.data(), payload.size());
    }
    return IStatus();
}

}  // namespace kvint
}  // namespace cyber_llama
