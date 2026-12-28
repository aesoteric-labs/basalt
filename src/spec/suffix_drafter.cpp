// src/spec/suffix_drafter.cpp - see include/basalt/spec/suffix_drafter.hpp.
#include "basalt/spec/suffix_drafter.hpp"

#include <algorithm>
#include <charconv>
#include <cstring>

namespace basalt::spec {

namespace {

uint64_t edge_hash(uint32_t parent, int32_t tok0, int32_t tok1, int32_t tok2) {
    uint64_t key = ((uint64_t) parent << 32) | (uint32_t) tok0;
    if (parent == 0) {
        key ^= (uint64_t) (uint32_t) tok1 * 0xbf58476d1ce4e5b9ull;
        key ^= (uint64_t) (uint32_t) tok2 * 0x94d049bb133111ebull;
    }
    key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ull;
    key = (key ^ (key >> 27)) * 0x94d049bb133111ebull;
    return key ^ (key >> 31);
}

}  // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match_, max_match)) {
    const size_t want = std::max(capacity_tokens, kInitialSlots / 2);
    while (max_cap_ < want * 2 && max_cap_ < (size_t{1} << 29)) max_cap_ <<= 1;
    nodes_.assign(1, Node{});
    table_.assign(kInitialSlots, Edge{});
}

void SuffixDrafter::reset() {
    hist_.clear();
    nodes_.assign(1, Node{});
    table_.assign(kInitialSlots, Edge{});
    occupied_ = 0;
    trie_match_ = {};
    last_match_ = 0;
    cursor_next_ = 0;
}

size_t SuffixDrafter::locate(uint32_t parent, uint32_t pos) const {
    const uint32_t depth = nodes_[parent].depth;
    const int32_t token = hist_[pos - depth];
    const int32_t t1 = parent == 0 ? hist_[pos - 1] : 0;
    const int32_t t2 = parent == 0 ? hist_[pos - 2] : 0;
    const size_t mask = table_.size() - 1;
    for (size_t at = (size_t) edge_hash(parent, token, t1, t2) & mask;; at = (at + 1) & mask) {
        const Edge e = table_[at];
        if (e.child == 0) return at;
        if (e.parent != parent) continue;
        const uint32_t prev = latest(e.child);
        if (hist_[prev - depth] == token && (parent != 0 || (hist_[prev - 1] == t1 && hist_[prev - 2] == t2)))
            return at;
    }
}

size_t SuffixDrafter::locate_after(uint32_t parent, const int32_t* extra, size_t cur) const {
    const size_t base_n = hist_.size();
    const auto at_tok = [&](size_t idx) -> int32_t {
        return idx < base_n ? hist_[idx] : extra[idx - base_n];
    };
    const uint32_t depth = nodes_[parent].depth;
    if ((size_t) depth > cur) return kNotFound;
    const int32_t token = at_tok(cur - depth);
    const int32_t t1 = parent == 0 ? at_tok(cur - 1) : 0;
    const int32_t t2 = parent == 0 ? at_tok(cur - 2) : 0;
    const size_t mask = table_.size() - 1;
    for (size_t at = (size_t) edge_hash(parent, token, t1, t2) & mask;; at = (at + 1) & mask) {
        const Edge e = table_[at];
        if (e.child == 0) return kNotFound;
        if (e.parent != parent) continue;
        const uint32_t prev = latest(e.child);
        if (hist_[prev - depth] == token && (parent != 0 || (hist_[prev - 1] == t1 && hist_[prev - 2] == t2)))
            return at;
    }
}

void SuffixDrafter::grow() {
    const size_t cap = std::min(max_cap_, table_.size() * 2);
    if (cap <= table_.size()) return;
    std::vector<Edge> old(cap);
    table_.swap(old);
    for (const Edge e : old) {
        if (e.child != 0) table_[locate(e.parent, latest(e.child))] = e;
    }
}

void SuffixDrafter::extend(uint32_t pos) {
    if ((occupied_ + 1) * 4 > table_.size() * 3 && table_.size() < max_cap_) grow();
    trie_match_ = {};
    uint32_t parent = 0;
    for (;;) {
        Node& node = nodes_[parent];
        const int32_t token = hist_[pos - node.depth];
        uint32_t* link = nullptr;
        if (parent != 0 && node.first.token == token) {
            link = &node.first.child;
        } else if (parent != 0 && node.second.token == token) {
            link = &node.second.child;
        } else {
            Edge& edge = table_[locate(parent, pos)];
            if (edge.child == 0) {
                if ((occupied_ + 1) * 4 <= table_.size() * 3) {
                    edge = Edge{parent, kLeaf | pos};
                    ++occupied_;
                }
                return;
            }
            link = &edge.child;
        }
        const uint32_t child = *link;
        const uint32_t old = latest(child);
        const uint32_t depth =
            (child & kLeaf) ? std::min<uint32_t>((uint32_t) max_match_, old + 1) : nodes_[child].depth;
        uint32_t common = parent != 0 ? node.depth + 1 : kRootOrder;
        while (common < depth && hist_[pos - common] == hist_[old - common]) ++common;
        // The latest end under this edge wins a tie; descending can only improve the match.
        trie_match_ = TrieMatch{common, old};
        if ((child & kLeaf) && common == depth) {
            // The newer leaf wins every match the old one could.
            *link = kLeaf | pos;
            return;
        }
        if (common < depth) {
            if (nodes_.size() < max_cap_) {
                // Replace the link before push_back can reallocate nodes_.
                const uint32_t id = (uint32_t) nodes_.size();
                *link = id;
                nodes_.push_back(
                    Node{common, pos, Branch{hist_[old - common], child}, Branch{hist_[pos - common], kLeaf | pos}});
            } else if (child & kLeaf) {
                *link = kLeaf | pos;
            } else {
                nodes_[child].end = pos;
            }
            return;
        }
        nodes_[child].end = pos;
        parent = child;
    }
}

bool SuffixDrafter::is_prefix_of(const int32_t* tokens, size_t n) const {
    const size_t h = hist_.size();
    return h <= n && (h == 0 || std::memcmp(hist_.data(), tokens, h * sizeof(int32_t)) == 0);
}

void SuffixDrafter::sync_prefix(const int32_t* tokens, size_t n, bool extend_hist) {
    if (!extend_hist) reset();
    last_match_ = 0;
    // A synchronized history is a fresh index: the cursor names a position in the history it was found in.
    cursor_next_ = 0;
    const size_t h = hist_.size();
    if (n > h) append(tokens + h, n - h);
}

void SuffixDrafter::sync(const int32_t* tokens, size_t n) {
    sync_prefix(tokens, n, is_prefix_of(tokens, n));
}

bool SuffixDrafter::sync_and_append(const int32_t* tokens, size_t n, int32_t pick, const SuffixDrafter* prepared) {
    const bool extend_hist = is_prefix_of(tokens, n);
    // Keep an ordinary extension cheap. Below capacity, equal histories retain the same positions regardless of table size.
    if ((!extend_hist || hist_.empty()) && prepared != nullptr && n < max_cap_ / 2 &&
        min_match_ == prepared->min_match_ && max_match_ == prepared->max_match_ && max_cap_ == prepared->max_cap_ &&
        !prepared->hist_.empty() && prepared->hist_.size() - 1 == n && prepared->hist_.back() == pick &&
        (n == 0 || std::memcmp(prepared->hist_.data(), tokens, n * sizeof(int32_t)) == 0)) {
        *this = *prepared;
        last_match_ = 0;
        // The copy brings prepared's cursor along, and this drafter's own names the history it is leaving: admission
        // hands out a fresh index with no cursor, and the caller's next propose() searches one out - an append only
        // advances a cursor a search established, it never establishes one.
        cursor_next_ = 0;
        return true;
    }
    sync_prefix(tokens, n, extend_hist);
    append(pick);
    return false;
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        // The appended token is the source's next token while the generation follows it; one token off and the
        // cursor no longer names a source, so it goes. Compared before push_back: at a lag of one the cursor sits
        // on the token just pushed, not on the source position it left.
        if (cursor_next_ != 0) {
            if (cursor_next_ < hist_.size() && hist_[cursor_next_] == tokens[i]) ++cursor_next_;
            else cursor_next_ = 0;
        }
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        if (end < kRootOrder - 1) {
            trie_match_ = {};
            continue;
        }
        if (end < (size_t) kLeaf) extend((uint32_t) end);
    }
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    // Read on from the position the last proposal used while the history still reproduces it: no search, and no
    // chance of answering with another occurrence of the same suffix. The source has to still clear min_match_,
    // the same bar the search has: below it the cursor is dropped and the search below decides. propose() does not
    // move the cursor here - serve calls it twice in a round (a launch-skip check, then the draft itself) with no
    // append() between, and a cursor that moved would hand the second call a proposal shifted by the first one's length.
    if (cursor_next_ != 0 && cursor_next_ <= cur) {
        int len = 0;
        while (len < max_match_ && cursor_next_ > (size_t) len &&
               hist_[cursor_next_ - 1 - (size_t) len] == hist_[cur - (size_t) len]) ++len;
        if (len >= min_match_) {
            last_match_ = len;
            int k = 0;
            for (size_t q = cursor_next_; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
            return k;
        }
        cursor_next_ = 0;
    }
    if ((int) trie_match_.length < min_match_ || (size_t) trie_match_.end >= cur) {
        cursor_next_ = 0;
        return 0;
    }
    last_match_ = (int) trie_match_.length;
    // The next round reads on from where this proposal starts: append() hands back hist_[best_end + 1] first, so
    // the cursor advances one token per accepted one while the history reproduces the source.
    cursor_next_ = (size_t) trie_match_.end + 1;
    int k = 0;
    // The continuation may run into the current suffix (periodic text); reading history up to `cur` is valid.
    for (size_t q = cursor_next_; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}

int SuffixDrafter::propose_after(const int32_t* extra, size_t extra_n, int max_k, int32_t* out, int* match_out) const {
    if (match_out) *match_out = 0;
    const size_t base_n = hist_.size(), tot = base_n + extra_n;
    if (tot < 4 || max_k <= 0) return 0;
    const size_t cur = tot - 1;
    const auto at = [&](size_t idx) -> int32_t {
        return idx < base_n ? hist_[idx] : extra[idx - base_n];
    };
    // A live cursor predicts the continuation of the source it locked onto. Run the same advance append() does -
    // the source may run on into the hypothetical tokens themselves, exactly as it may into the accepted ones -
    // and report the match the next propose() re-verifies backwards at its tail, so a launch-skip check and the
    // draft it stands for cannot report different matches. The bar is the search's own: below min_match_ the
    // cursor is dropped and the search decides, exactly as it does after a real append.
    if (cursor_next_ != 0) {
        size_t pos = cursor_next_;
        bool live = true;
        for (size_t i = 0; i < extra_n; ++i) {
            if (pos < base_n + i && at(pos) == extra[i]) ++pos;
            else { live = false; break; }
        }
        if (live && pos <= cur) {
            int len = 0;
            while (len < max_match_ && pos > (size_t) len &&
                   at(pos - 1 - (size_t) len) == at(cur - (size_t) len)) ++len;
            if (len >= min_match_) {
                if (match_out) *match_out = len;
                int k = 0;
                for (size_t q = pos; q <= cur && k < max_k; ++q) out[k++] = at(q);
                return k;
            }
        }
    }
    if (extra_n == 0) {
        if ((int) trie_match_.length < min_match_ || (size_t) trie_match_.end >= cur) return 0;
        if (match_out) *match_out = (int) trie_match_.length;
        int k = 0;
        for (size_t q = (size_t) trie_match_.end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
        return k;
    }
    size_t best_end = 0;
    int best_len = 0;
    // Matches ending inside the unindexed extra tail (most recent first, so ties keep the newer).
    for (size_t p = cur - 1; p >= base_n && p < cur; --p) {
        int len = 0;
        while (len < max_match_ && len <= (int) p && at(p - (size_t) len) == at(cur - (size_t) len)) ++len;
        if (len > best_len) { best_len = len; best_end = p; }
        if (p == 0) break;
    }
    // Read-only descent through the compressed reverse trie for matches ending inside hist_.
    if (base_n >= kRootOrder) {
        uint32_t parent = 0;
        for (;;) {
            const Node& node = nodes_[parent];
            if ((size_t) node.depth > cur) break;
            const int32_t token = at(cur - node.depth);
            uint32_t child = 0;
            if (parent != 0 && node.first.token == token) {
                child = node.first.child;
            } else if (parent != 0 && node.second.token == token) {
                child = node.second.child;
            } else {
                const size_t slot = locate_after(parent, extra, cur);
                if (slot == kNotFound) break;
                child = table_[slot].child;
            }
            const uint32_t old = latest(child);
            const uint32_t depth =
                (child & kLeaf) ? std::min<uint32_t>((uint32_t) max_match_, old + 1) : nodes_[child].depth;
            uint32_t common = parent != 0 ? node.depth + 1 : kRootOrder;
            while (common < depth && (size_t) common <= cur && at(cur - common) == hist_[old - common]) ++common;
            if ((int) common > best_len || ((int) common == best_len && (size_t) old > best_end)) {
                best_len = (int) common;
                best_end = old;
            }
            if ((child & kLeaf) || common < depth) break;
            parent = child;
        }
    }
    if (best_len < min_match_) return 0;
    if (match_out) *match_out = best_len;
    int k = 0;
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = at(q);
    return k;
}

// Look for a repeated layout in committed output. At least half the positions must be identical in
// three successive blocks. Others can repeat over a longer cycle, advance in equal
// steps or follow a list in the prompt. Stop at the first unknown piece.
int SuffixDrafter::propose_series(size_t generated, int cap, int32_t* out,
                                  const std::function<std::string_view(int32_t)>& bytes,
                                  const std::function<int32_t(std::string_view)>& piece, bool prompt_numbers) const {
    constexpr int max_stride = 256;   // bound the search independently of context length
    constexpr int max_cycle = 4;
    const int n = (int) std::min({generated, hist_.size(), (size_t) max_stride * 2 * max_cycle});
    if (n < 3 * LONG_ORDER || cap < LONG_ORDER) return 0;
    const int32_t* end = hist_.data() + hist_.size();
    if (bytes(end[-1]).empty()) return 0;
    auto number = [](std::string_view s, uint32_t& value) {
        if (s.empty() || s.front() < '0' || s.front() > '9' || (s.size() > 1 && s.front() == '0')) return false;
        const auto r = std::from_chars(s.data(), s.data() + s.size(), value);
        return r.ec == std::errc{} && r.ptr == s.data() + s.size();
    };
    // Scan the prompt tail at most once per window. Control tokens separate lists.
    auto following = [&](const int32_t* col, int stride) -> int32_t {
        const size_t stop = hist_.size() - generated;
        int32_t x = -1, y = -1, z = -1, next = -1;
        for (size_t i = stop - std::min<size_t>(stop, 2048); i < stop; ++i) {
            const int32_t id = hist_[i];
            const auto s = bytes(id);
            if (s.empty()) { x = y = z = -1; continue; }
            uint32_t value;
            if (!number(s, value)) continue;
            if (x == col[-2 * stride] && y == col[-stride] && z == col[0]) {
                if (next >= 0 && next != id) return -1;
                next = id;
            }
            x = y;
            y = z;
            z = id;
        }
        return next;
    };
    // Some tokenizers split every decimal digit. Advance a fixed-width counter
    // as one number so a carry can change a previously constant column.
    auto digit = [&](int32_t token) {
        const std::string_view s = bytes(token);
        return s.size() == 1 && s[0] >= '0' && s[0] <= '9' ? s[0] - '0' : -1;
    };
    auto digit_run = [&](const int32_t* col, int stride, int k) {
        if (digit(*col) < 0) return 0;
        const int32_t* first = col;
        const int32_t* last = col + 1;
        while (first - 2 * stride > end - n && digit(first[-1]) >= 0) --first;
        while (last < end && digit(*last) >= 0) ++last;
        const int width = (int) (last - first);
        if (width < 2 || width > 9 || last == end || first - 2 * stride == end - n) return 0;
        int value[3] = {};
        for (int row = 0; row < 3; ++row) {
            const int32_t* r = first - row * stride;
            if (digit(r[-1]) >= 0 || digit(r[width]) >= 0) return 0;
            for (int i = 0; i < width; ++i) {
                const int d = digit(r[i]);
                if (d < 0 || (i == 0 && d == 0)) return 0;
                value[row] = 10 * value[row] + d;
            }
        }
        const int64_t step = value[0] - value[1];
        if (step != value[1] - value[2]) return 0;
        const int64_t next = value[0] + step * (1 + k / stride);
        if (next < 0 || next > 999999999) return 0;
        char digits[9];
        const auto r = std::to_chars(digits, digits + sizeof digits, next);
        if (r.ptr - digits != width) return 0;
        const int count = std::min(cap - k, (int) (last - col));
        for (int i = 0; i < count; ++i) {
            const int32_t id = piece({digits + (col - first) + i, 1});
            if (id < 0) return 0;
            out[k + i] = id;
        }
        return count;
    };
    for (int stride = 2; stride <= std::min(n / 3, max_stride); ++stride) {
        int changes = 0;
        for (int i = 1; i <= stride; ++i) {
            if (end[-i] == end[-i - stride] && end[-i] == end[-i - 2 * stride]) continue;
            if (++changes > stride / 2) break;
        }
        if (changes > stride / 2) continue;
        // A new field can shift the entire layout by a token. A run of mismatches at
        // the tail invalidates that stride even while the older blocks still agree.
        if (end[-1] != end[-1 - stride] && end[-2] != end[-2 - stride]) continue;
        int k = 0;
        for (; k < cap; ++k) {
            const int32_t* col = end - stride + k % stride;
            int32_t id = -1;
            const int digits = digit_run(col, stride, k);
            if (digits > 0) {
                k += digits - 1;
                continue;
            }
            // Require two full repetitions of a cycle (three observations for a constant).
            for (int cycle = 1; cycle <= max_cycle; ++cycle) {
                const int count = std::max(3, 2 * cycle);
                if (count * stride > n) break;
                int j = cycle;
                while (j < count && col[-j * stride] == col[(cycle - j) * stride]) ++j;
                if (j == count) {
                    id = col[(k / stride % cycle + 1 - cycle) * stride];
                    break;
                }
            }
            if (id < 0) {
                uint32_t a, b, c;
                if (!number(bytes(col[0]), a) || !number(bytes(col[-stride]), b) || !number(bytes(col[-2 * stride]), c)) break;
                const int64_t step = (int64_t) a - b;
                if (step != (int64_t) b - c) {
                    if (!prompt_numbers || generated >= hist_.size() || k >= stride ||
                        stride < LONG_ORDER || stride - changes < 6) break;
                    prompt_numbers = false;
                    id = following(col, stride);
                } else {
                    const int64_t next = a + step * (1 + k / stride);
                    if (next < 0 || next > UINT32_MAX) break;
                    char digits[10];
                    const auto r = std::to_chars(digits, digits + sizeof digits, (uint32_t) next);
                    id = piece({digits, (size_t) (r.ptr - digits)});
                }
            }
            if (id < 0 || bytes(id).empty()) break;
            out[k] = id;
        }
        if (k >= LONG_ORDER) return k;
    }
    return 0;
}

}  // namespace basalt::spec
