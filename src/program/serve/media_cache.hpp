// Immutable embedding records retained independently of requests (header-only, no GPU).
// Supports strict per-scope isolation and exact-byte content reuse for zero-re-encode multimodal continuations.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <list>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace basalt::program::serve {

/// True when every float in `[data, data + count)` is finite (rejects NaN and +/-Inf).
inline bool embeddings_finite(const float* data, size_t count) {
    if (count == 0) return true;
    if (data == nullptr) return false;
    for (size_t i = 0; i < count; ++i)
        if (!std::isfinite(data[i])) return false;
    return true;
}

// A block owns shared immutable float rows and the metadata needed to read them.
// A request keeps its ownership even when the cache evicts the handle.
template<class Block>
class MediaCache {
    struct Entry {
        std::string id;
        std::string scope;
        uint64_t content_key = 0;
        std::vector<uint8_t> raw_key;
        size_t accounted_bytes = 0;
        Block block;
    };
    std::list<Entry> entries_;
    size_t bytes_ = 0;
    size_t budget_;
    uint64_t serial_ = 0;
    std::string epoch_;

    static uint64_t hash_bytes(const uint8_t* data, size_t len) {
        uint64_t h = 14695981039346656037ull;
        for (size_t i = 0; i < len; ++i) {
            h ^= (uint64_t) data[i];
            h *= 1099511628211ull;
        }
        return h == 0 ? 1 : h;
    }

    std::string next_id() {
        if (epoch_.empty()) {
            std::random_device random;
            for (int i = 0; i < 4; ++i) epoch_ += std::to_string(random()) + "-";
        }
        return epoch_ + std::to_string(++serial_);
    }

    void evict_for(size_t needed) {
        while (bytes_ > budget_ - needed && !entries_.empty()) {
            bytes_ -= entries_.back().accounted_bytes;
            entries_.pop_back();
        }
    }

public:
    explicit MediaCache(size_t budget = 256ull << 20) : budget_(budget) {}

    /// Stores an immutable block, optionally bound to `scope` and a `content_key`.
    /// Rejects null or non-finite rows and blocks exceeding `budget_`.
    std::string put(Block block, std::string_view scope = {}, uint64_t content_key = 0) {
        if (!block.rows || !embeddings_finite(block.rows->data(), block.rows->size())) return {};
        const size_t bytes = block.rows->size() * sizeof(float);
        if (bytes > budget_) return {};
        if (content_key != 0) {
            for (auto it = entries_.begin(); it != entries_.end(); ++it) {
                if (it->scope == scope && it->content_key == content_key && it->raw_key.empty()) {
                    entries_.splice(entries_.begin(), entries_, it);
                    return it->id;
                }
            }
        }
        evict_for(bytes);
        const std::string id = next_id();
        entries_.push_front({id, std::string(scope), content_key, {}, bytes, std::move(block)});
        bytes_ += bytes;
        return id;
    }

    /// Stores an encoded block keyed by exact raw image bytes within `scope` for zero-re-encode continuations.
    /// Never shares entries across distinct scopes.
    std::string put_encoded(std::string_view scope, const uint8_t* raw, size_t raw_len, Block block) {
        if (raw == nullptr || raw_len == 0 || !block.rows ||
            !embeddings_finite(block.rows->data(), block.rows->size())) return {};
        const size_t row_bytes = block.rows->size() * sizeof(float);
        if (row_bytes > (std::numeric_limits<size_t>::max)() - raw_len) return {};
        const size_t total = row_bytes + raw_len;
        if (total > budget_) return {};
        const uint64_t h = hash_bytes(raw, raw_len);
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->scope == scope && it->content_key == h && it->raw_key.size() == raw_len &&
                std::memcmp(it->raw_key.data(), raw, raw_len) == 0) {
                entries_.splice(entries_.begin(), entries_, it);
                return it->id;
            }
        }
        evict_for(total);
        const std::string id = next_id();
        std::vector<uint8_t> key_copy(raw, raw + raw_len);
        entries_.push_front({id, std::string(scope), h, std::move(key_copy), total, std::move(block)});
        bytes_ += total;
        return id;
    }

    /// Resolves a handle, enforcing strict tenant scope isolation: any entry stored with a non-empty scope
    /// is only visible to callers presenting that exact same scope.
    bool get(const std::string& id, std::string_view scope, Block& block) {
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->id != id) continue;
            if (!it->scope.empty() && it->scope != scope) return false;
            block = it->block;
            entries_.splice(entries_.begin(), entries_, it);
            return true;
        }
        return false;
    }

    /// Legacy unscoped handle lookup; cannot resolve entries bound to a non-empty tenant scope.
    bool get(const std::string& id, Block& block) { return get(id, std::string_view{}, block); }

    /// Resolves a block by `(scope, content_key)` with strict scope matching.
    bool get_by_key(std::string_view scope, uint64_t content_key, Block& block) {
        if (content_key == 0) return false;
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->scope != scope || it->content_key != content_key || !it->raw_key.empty()) continue;
            block = it->block;
            entries_.splice(entries_.begin(), entries_, it);
            return true;
        }
        return false;
    }

    /// Resolves an encoded block by exact raw image bytes within `scope` (zero re-encode on hit).
    bool get_encoded(std::string_view scope, const uint8_t* raw, size_t raw_len, std::string& out_id, Block& block) {
        if (raw == nullptr || raw_len == 0) return false;
        const uint64_t h = hash_bytes(raw, raw_len);
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->scope != scope || it->content_key != h || it->raw_key.size() != raw_len) continue;
            if (std::memcmp(it->raw_key.data(), raw, raw_len) != 0) continue;
            out_id = it->id;
            block = it->block;
            entries_.splice(entries_.begin(), entries_, it);
            return true;
        }
        return false;
    }

    void erase_scope(std::string_view scope) {
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (it->scope == scope) {
                bytes_ -= it->accounted_bytes;
                it = entries_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void clear() {
        entries_.clear();
        bytes_ = 0;
    }

    size_t bytes() const { return bytes_; }
    size_t size() const { return entries_.size(); }
    size_t budget() const { return budget_; }
};

} // namespace basalt::program::serve
