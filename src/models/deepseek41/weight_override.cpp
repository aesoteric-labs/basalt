// src/models/deepseek41/weight_override.cpp - load-time dense tensor override parser, validator, and quantizer.
#include "models/deepseek41/weight_override.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string_view>
#include <thread>
#include <vector>

namespace basalt::models::deepseek41 {
namespace {

using core::Json;

constexpr uint64_t kMaxSafetensorsHeaderBytes = 16ull << 20;   // 16 MiB cap

constexpr int kGgmlF32 = 0;
constexpr int kGgmlF16 = 1;
constexpr int kGgmlQ8_0 = 8;
constexpr int kGgmlQ6_K = 14;
constexpr int kGgmlBF16 = 30;

struct FdGuard {
    int fd = -1;
    ~FdGuard() {
        if (fd >= 0) platform::close_fd(fd);
    }
    FdGuard(const FdGuard&) = delete;
    FdGuard& operator=(const FdGuard&) = delete;
    explicit FdGuard(int f) : fd(f) {}
};

bool ends_with(std::string_view s, std::string_view suf) {
    return s.size() >= suf.size() && s.substr(s.size() - suf.size()) == suf;
}

bool starts_with(std::string_view s, std::string_view pre) {
    return s.size() >= pre.size() && s.substr(0, pre.size()) == pre;
}

std::string join_path(const std::string& dir, const std::string& name) {
    if (dir.empty()) return name;
    if (dir.back() == '/' || dir.back() == '\\') return dir + name;
    return dir + "/" + name;
}

bool is_scale_key(std::string_view name) {
    return ends_with(name, ".scale") || ends_with(name, ".weight_scale_inv") || ends_with(name, "_scale_inv");
}

uint64_t safetensors_dtype_bytes(std::string_view dtype) {
    if (dtype == "F32") return 4;
    if (dtype == "F16" || dtype == "BF16") return 2;
    if (dtype == "F8_E4M3" || dtype == "F8_E8M0" || dtype == "U8") return 1;
    return 0;
}

bool is_supported_weight_dtype(std::string_view dtype) {
    return dtype == "F32" || dtype == "F16" || dtype == "BF16" || dtype == "F8_E4M3";
}

bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t& out) {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) return false;
    out = a * b;
    return true;
}

uint64_t ceil_div(uint64_t n, uint64_t d) {
    return (n + d - 1) / d;
}

std::string format_shape(const std::vector<uint64_t>& shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) s += ", ";
        s += std::to_string(shape[i]);
    }
    s += "]";
    return s;
}

bool parse_safetensors_file(const std::string& path, int file_idx,
                            std::map<std::string, SafetensorsEntry>& all_tensors,
                            std::string& err) {
    uint64_t fsize = 0;
    if (!platform::file_size(path, fsize) || fsize < 8) {
        err = "cannot stat or invalid safetensors file: " + path;
        return false;
    }
    FdGuard fg(platform::open_fd_utf8(path));
    if (fg.fd < 0) {
        err = "cannot open safetensors file: " + path;
        return false;
    }
    uint8_t len_buf[8];
    if (!platform::pread_all(fg.fd, len_buf, 8, 0)) {
        err = "cannot read safetensors header length: " + path;
        return false;
    }
    uint64_t hdr_len = 0;
    for (int i = 0; i < 8; ++i) hdr_len |= (uint64_t) len_buf[i] << (i * 8);
    if (hdr_len == 0 || hdr_len > kMaxSafetensorsHeaderBytes || hdr_len > fsize - 8) {
        err = "invalid safetensors header length (" + std::to_string(hdr_len) + " bytes) in " + path;
        return false;
    }
    std::string hdr((size_t) hdr_len, '\0');
    if (!platform::pread_all(fg.fd, hdr.data(), hdr_len, 8)) {
        err = "cannot read safetensors header: " + path;
        return false;
    }
    Json root;
    std::string jerr;
    if (!core::parse_json(hdr.data(), hdr.size(), root, jerr) || !root.is_object()) {
        err = "malformed safetensors JSON header in " + path + (jerr.empty() ? "" : (": " + jerr));
        return false;
    }

    const uint64_t data_base = 8 + hdr_len;
    const uint64_t payload_bytes = fsize - data_base;

    struct Span {
        uint64_t lo = 0;
        uint64_t hi = 0;
        std::string name;
    };
    std::vector<Span> spans;
    spans.reserve(root.members.size());

    for (const auto& [name, val] : root.members) {
        if (name == "__metadata__") continue;
        if (!val.is_object()) {
            err = "safetensors entry '" + name + "' is not an object in " + path;
            return false;
        }
        const Json* dt = val.get("dtype");
        const Json* sh = val.get("shape");
        const Json* off = val.get("data_offsets");
        if (!dt || !dt->is_string() || !sh || !sh->is_array() || !off || !off->is_array()) {
            err = "incomplete safetensors metadata for '" + name + "' in " + path;
            return false;
        }
        if (sh->count != sh->items.size()) {
            err = "safetensors shape array truncated for '" + name + "' in " + path;
            return false;
        }
        if (off->count != 2 || off->items.size() != 2) {
            err = "safetensors data_offsets must have 2 elements for '" + name + "' in " + path;
            return false;
        }
        const uint64_t elem_bytes = safetensors_dtype_bytes(dt->s);
        if (elem_bytes == 0) {
            err = "unsupported safetensors dtype '" + dt->s + "' for '" + name + "' in " + path;
            return false;
        }
        std::vector<uint64_t> shape;
        shape.reserve(sh->items.size());
        uint64_t elems = 1;
        for (const Json& d : sh->items) {
            if (d.type != Json::Type::Int || d.neg) {
                err = "invalid shape dimension for '" + name + "' in " + path;
                return false;
            }
            const uint64_t dim = d.u64();
            if (!mul_u64_checked(elems, dim, elems)) {
                err = "shape element count overflow for '" + name + "' in " + path;
                return false;
            }
            shape.push_back(dim);
        }
        const Json& jlo = off->items[0];
        const Json& jhi = off->items[1];
        if (jlo.type != Json::Type::Int || jlo.neg || jhi.type != Json::Type::Int || jhi.neg) {
            err = "invalid data_offsets for '" + name + "' in " + path;
            return false;
        }
        const uint64_t lo = jlo.u64();
        const uint64_t hi = jhi.u64();
        if (lo > hi || hi > payload_bytes) {
            err = "out-of-range data_offsets [" + std::to_string(lo) + ", " + std::to_string(hi) +
                  "] for '" + name + "' in " + path;
            return false;
        }
        uint64_t want_bytes = 0;
        if (!mul_u64_checked(elems, elem_bytes, want_bytes) || (hi - lo) != want_bytes) {
            err = "data_offsets byte size mismatch for '" + name + "' in " + path +
                  " (got " + std::to_string(hi - lo) + ", expected " + std::to_string(want_bytes) + ")";
            return false;
        }
        if (all_tensors.find(name) != all_tensors.end()) {
            err = "duplicate tensor key '" + name + "' across safetensors files (" + path + ")";
            return false;
        }
        if (hi > lo) spans.push_back(Span{lo, hi, name});

        SafetensorsEntry entry;
        entry.file_index = file_idx;
        entry.raw_name = name;
        entry.dtype = dt->s;
        entry.shape = std::move(shape);
        entry.file_offset = data_base + lo;
        entry.bytes = hi - lo;
        all_tensors.emplace(name, std::move(entry));
    }

    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) {
        return a.lo != b.lo ? a.lo < b.lo : a.hi < b.hi;
    });
    for (size_t i = 0; i + 1 < spans.size(); ++i) {
        if (spans[i].hi > spans[i + 1].lo) {
            err = "overlapping data_offsets between '" + spans[i].name + "' and '" + spans[i + 1].name +
                  "' in " + path;
            return false;
        }
    }
    return true;
}

void push_unique(std::vector<std::string>& out, std::string cand) {
    if (std::find(out.begin(), out.end(), cand) == out.end()) out.push_back(std::move(cand));
}

bool find_companion_scale(const std::string& weight_name,
                          const std::map<std::string, SafetensorsEntry>& raw,
                          SafetensorsEntry& scale_out,
                          std::string& err) {
    auto build_candidates = [](const std::string& wname) {
        std::string base = ends_with(wname, ".weight") ? wname.substr(0, wname.size() - 7) : wname;
        std::vector<std::string> cands;
        push_unique(cands, base + ".scale");
        push_unique(cands, base + ".weight_scale_inv");
        push_unique(cands, wname + "_scale_inv");
        push_unique(cands, base + "_scale_inv");
        if (base != wname) push_unique(cands, wname + ".scale");
        return cands;
    };

    auto lookup_tier = [&](const std::vector<std::string>& cands, int& found_count) -> bool {
        found_count = 0;
        const SafetensorsEntry* matched = nullptr;
        for (const std::string& c : cands) {
            auto it = raw.find(c);
            if (it != raw.end()) {
                matched = &it->second;
                ++found_count;
            }
        }
        if (found_count == 1) {
            scale_out = *matched;
            return true;
        }
        return false;
    };

    int n = 0;
    if (lookup_tier(build_candidates(weight_name), n)) return true;
    if (n > 1) {
        err = "ambiguous companion scale tensors for F8_E4M3 weight '" + weight_name + "'";
        return false;
    }

    // Fallback: toggle optional "model." prefix between weight and scale files.
    const std::string alt = starts_with(weight_name, "model.") ? weight_name.substr(6) : ("model." + weight_name);
    if (lookup_tier(build_candidates(alt), n)) return true;
    if (n > 1) {
        err = "ambiguous companion scale tensors for F8_E4M3 weight '" + weight_name + "'";
        return false;
    }
    err = "missing companion scale tensor for F8_E4M3 weight '" + weight_name + "'";
    return false;
}

const std::array<float, 256>& fp8_e4m3_lut() {
    static const std::array<float, 256> lut = [] {
        std::array<float, 256> t{};
        for (int b = 0; b < 256; ++b) {
            const float sign = (b & 0x80) ? -1.0f : 1.0f;
            const int e = (b >> 3) & 0x0F;
            const int m = b & 0x07;
            if (e == 15 && m == 7) {
                t[(size_t) b] = std::numeric_limits<float>::quiet_NaN();
            } else if (e == 0) {
                t[(size_t) b] = sign * ((float) m * (1.0f / 512.0f));
            } else {
                t[(size_t) b] = sign * (1.0f + (float) m * 0.125f) * std::ldexp(1.0f, e - 7);
            }
        }
        return t;
    }();
    return lut;
}

float e8m0_to_f32(uint8_t e) {
    // OCP E8M0: scale = 2^(e - 127) for e in [0..254]. e == 0xFF (NaN) is rejected before calling.
    const uint32_t bits = e == 0 ? 0x00400000u : ((uint32_t) e << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

bool read_entry_bytes(const WeightOverrideSet& set, const SafetensorsEntry& e, std::vector<uint8_t>& buf,
                      std::string& err) {
    if (e.file_index < 0 || (size_t) e.file_index >= set.files.size()) {
        err = "internal error: invalid file index for '" + e.raw_name + "'";
        return false;
    }
    const std::string& path = set.files[(size_t) e.file_index];
    FdGuard fg(platform::open_fd_utf8(path));
    if (fg.fd < 0) {
        err = "cannot open safetensors file: " + path;
        return false;
    }
    buf.resize((size_t) e.bytes);
    if (e.bytes > 0 && !platform::pread_all(fg.fd, buf.data(), e.bytes, e.file_offset)) {
        err = "cannot read tensor '" + e.raw_name + "' from " + path;
        return false;
    }
    return true;
}

bool target_row_bytes(int type, uint64_t cols, uint64_t& row_bytes, std::string& err) {
    switch (type) {
        case kGgmlF32:
            return mul_u64_checked(cols, 4, row_bytes);
        case kGgmlF16:
        case kGgmlBF16:
            return mul_u64_checked(cols, 2, row_bytes);
        case kGgmlQ8_0:
            if (cols % 32 != 0) {
                err = "Q8_0 target innermost dimension (" + std::to_string(cols) + ") is not a multiple of 32";
                return false;
            }
            return mul_u64_checked(cols / 32, 34, row_bytes);
        case kGgmlQ6_K:
            if (cols % 256 != 0) {
                err = "Q6_K target innermost dimension (" + std::to_string(cols) + ") is not a multiple of 256";
                return false;
            }
            return mul_u64_checked(cols / 256, 210, row_bytes);
        default:
            err = "unsupported target ggml dtype " + std::to_string(type) +
                  " (supported: Q8_0, Q6_K, BF16, F16, F32)";
            return false;
    }
}

bool decode_row_to_f32(const ResolvedOverride& ov,
                       const uint8_t* raw_weight,
                       const float* scales_f32,
                       uint64_t s_cols,
                       uint64_t row,
                       uint64_t cols,
                       float* dst,
                       std::string& err) {
    const std::string& dt = ov.weight.dtype;
    if (dt == "F32") {
        const uint8_t* src = raw_weight + row * cols * 4;
        for (uint64_t c = 0; c < cols; ++c) {
            float v = 0.0f;
            std::memcpy(&v, src + c * 4, 4);
            if (!std::isfinite(v)) {
                err = "non-finite F32 weight in '" + ov.weight.raw_name + "'";
                return false;
            }
            dst[c] = v;
        }
        return true;
    }
    if (dt == "F16") {
        const uint8_t* src = raw_weight + row * cols * 2;
        for (uint64_t c = 0; c < cols; ++c) {
            uint16_t h = 0;
            std::memcpy(&h, src + c * 2, 2);
            if ((h & 0x7C00u) == 0x7C00u) {
                err = "non-finite F16 weight in '" + ov.weight.raw_name + "'";
                return false;
            }
            dst[c] = basalt::kernels::f32_from_f16(h);
        }
        return true;
    }
    if (dt == "BF16") {
        const uint8_t* src = raw_weight + row * cols * 2;
        for (uint64_t c = 0; c < cols; ++c) {
            uint16_t h = 0;
            std::memcpy(&h, src + c * 2, 2);
            if ((h & 0x7F80u) == 0x7F80u) {
                err = "non-finite BF16 weight in '" + ov.weight.raw_name + "'";
                return false;
            }
            dst[c] = basalt::kernels::f32_from_bf16(h);
        }
        return true;
    }
    if (dt == "F8_E4M3") {
        const auto& lut = fp8_e4m3_lut();
        const uint8_t* src = raw_weight + row * cols;
        const uint64_t bs = (uint64_t) ov.scale_block;
        const float* srow = scales_f32 + (row / bs) * s_cols;
        for (uint64_t c = 0; c < cols; ++c) {
            const uint8_t code = src[c];
            if ((code & 0x7Fu) == 0x7Fu) {
                err = "NaN F8_E4M3 weight in '" + ov.weight.raw_name + "'";
                return false;
            }
            const float v = lut[code] * srow[c / bs];
            if (!std::isfinite(v)) {
                err = "non-finite scaled F8_E4M3 weight in '" + ov.weight.raw_name + "'";
                return false;
            }
            dst[c] = v;
        }
        return true;
    }
    err = "unsupported weight dtype '" + dt + "' for '" + ov.weight.raw_name + "'";
    return false;
}

bool encode_row_from_f32(int target_type, const float* src, uint64_t cols, uint8_t* dst, std::string& err) {
    switch (target_type) {
        case kGgmlF32:
            std::memcpy(dst, src, (size_t) (cols * 4));
            return true;
        case kGgmlF16:
            for (uint64_t c = 0; c < cols; ++c) {
                const uint16_t h = basalt::kernels::f16_from_f32(src[c]);
                if ((h & 0x7C00u) == 0x7C00u) {
                    err = "weight value overflowed F16 range";
                    return false;
                }
                std::memcpy(dst + c * 2, &h, 2);
            }
            return true;
        case kGgmlBF16:
            for (uint64_t c = 0; c < cols; ++c) {
                const uint16_t h = basalt::kernels::bf16_from_f32(src[c]);
                if ((h & 0x7F80u) == 0x7F80u) {
                    err = "weight value overflowed BF16 range";
                    return false;
                }
                std::memcpy(dst + c * 2, &h, 2);
            }
            return true;
        case kGgmlQ8_0:
            return quantize_f32_q8_0(src, cols, dst, err);
        case kGgmlQ6_K:
            return quantize_f32_q6_k(src, cols, dst, err);
        default:
            err = "unsupported target ggml dtype " + std::to_string(target_type);
            return false;
    }
}

}  // namespace

std::string map_override_tensor_name(const std::string& name) {
    std::string_view sv(name);
    if (starts_with(sv, "model.")) sv.remove_prefix(6);
    if (!starts_with(sv, "layers.")) return name;
    sv.remove_prefix(7);
    size_t digits = 0;
    while (digits < sv.size() && sv[digits] >= '0' && sv[digits] <= '9') ++digits;
    if (digits == 0 || digits >= sv.size() || sv[digits] != '.') return name;
    const std::string_view layer = sv.substr(0, digits);
    const std::string_view rest = sv.substr(digits + 1);
    const char* gguf_suffix = nullptr;
    if (rest == "attn.wo_b.weight" || rest == "self_attn.wo_b.weight") {
        gguf_suffix = "attn_output_b.weight";
    } else if (rest == "ffn.shared_experts.w2.weight") {
        gguf_suffix = "ffn_down_shexp.weight";
    } else if (rest == "ffn.shared_experts.w1.weight") {
        gguf_suffix = "ffn_gate_shexp.weight";
    } else if (rest == "ffn.shared_experts.w3.weight") {
        gguf_suffix = "ffn_up_shexp.weight";
    }
    if (!gguf_suffix) return name;
    std::string out;
    out.reserve(4 + layer.size() + 1 + std::strlen(gguf_suffix));
    out += "blk.";
    out.append(layer.data(), layer.size());
    out += '.';
    out += gguf_suffix;
    return out;
}

bool open_weight_overrides(const std::string& path, WeightOverrideSet& out, std::string& err) {
    out = WeightOverrideSet{};
    if (path.empty()) {
        err = "empty weight-override path";
        return false;
    }
    uint64_t fsize = 0;
    if (platform::file_size(path, fsize)) {
        out.files.push_back(path);
    } else {
        std::vector<platform::DirFile> entries;
        if (!platform::list_files(path, entries)) {
            err = "path does not exist or cannot be opened: " + path;
            return false;
        }
        std::vector<std::string> names;
        for (const platform::DirFile& df : entries) {
            if (ends_with(df.name, ".safetensors")) names.push_back(df.name);
        }
        std::sort(names.begin(), names.end());
        if (names.empty()) {
            err = "no .safetensors files found in directory: " + path;
            return false;
        }
        out.files.reserve(names.size());
        for (const std::string& n : names) out.files.push_back(join_path(path, n));
    }

    for (size_t i = 0; i < out.files.size(); ++i) {
        if (!parse_safetensors_file(out.files[i], (int) i, out.raw_tensors, err)) return false;
    }

    for (const auto& [name, entry] : out.raw_tensors) {
        if (is_scale_key(name)) continue;
        if (!is_supported_weight_dtype(entry.dtype)) {
            err = "unsupported source weight dtype '" + entry.dtype + "' for '" + name + "'";
            return false;
        }
        if (entry.shape.empty()) {
            err = "scalar weight tensor '" + name + "' is not supported";
            return false;
        }
        for (uint64_t d : entry.shape) {
            if (d == 0) {
                err = "zero-sized weight tensor '" + name + "' is not supported";
                return false;
            }
        }
        const std::string target = map_override_tensor_name(name);
        if (out.overrides.find(target) != out.overrides.end()) {
            err = "duplicate weight override targeting '" + target + "' (from '" + name + "')";
            return false;
        }

        ResolvedOverride ov;
        ov.target_name = target;
        ov.weight = entry;
        if (entry.dtype == "F8_E4M3") {
            if (entry.shape.size() != 2) {
                err = "F8_E4M3 weight '" + name + "' must be 2D, got " + format_shape(entry.shape);
                return false;
            }
            if (!find_companion_scale(name, out.raw_tensors, ov.scale, err)) return false;
            if (ov.scale.shape.size() != 2) {
                err = "companion scale '" + ov.scale.raw_name + "' must be 2D, got " + format_shape(ov.scale.shape);
                return false;
            }
            const uint64_t rows = entry.shape[0];
            const uint64_t cols = entry.shape[1];
            const uint64_t s_rows = ov.scale.shape[0];
            const uint64_t s_cols = ov.scale.shape[1];
            if (ov.scale.dtype == "F8_E8M0" || ov.scale.dtype == "U8") {
                if (s_rows != ceil_div(rows, 32) || s_cols != ceil_div(cols, 32)) {
                    err = "scale shape mismatch for '" + name + "': scale '" + ov.scale.raw_name + "' has " +
                          format_shape(ov.scale.shape) + ", expected [" + std::to_string(ceil_div(rows, 32)) +
                          ", " + std::to_string(ceil_div(cols, 32)) + "]";
                    return false;
                }
                ov.scale_block = 32;
            } else if (ov.scale.dtype == "F32") {
                if (s_rows == ceil_div(rows, 32) && s_cols == ceil_div(cols, 32)) {
                    ov.scale_block = 32;
                } else if (s_rows == ceil_div(rows, 128) && s_cols == ceil_div(cols, 128)) {
                    ov.scale_block = 128;
                } else {
                    err = "F32 scale shape mismatch for '" + name + "': scale '" + ov.scale.raw_name + "' has " +
                          format_shape(ov.scale.shape) + " for weight " + format_shape(entry.shape) +
                          " (expected 32x32 or 128x128 block grid)";
                    return false;
                }
            } else {
                err = "unsupported scale dtype '" + ov.scale.dtype + "' for '" + ov.scale.raw_name + "'";
                return false;
            }
            ov.has_scale = true;
        }
        out.overrides.emplace(target, std::move(ov));
    }

    if (out.overrides.empty()) {
        err = "no override weight tensors found in " + path;
        return false;
    }
    return true;
}

bool validate_weight_overrides(const WeightOverrideSet& set,
                               const std::map<std::string, OverrideTarget>& targets,
                               std::string& err) {
    if (set.overrides.empty()) {
        err = "no weight overrides loaded";
        return false;
    }
    for (const auto& [target_name, ov] : set.overrides) {
        if (target_name == "token_embd.weight" || target_name == "per_layer_token_embd.weight") {
            err = "cannot override file-backed tensor '" + target_name + "'";
            return false;
        }
        auto it = targets.find(target_name);
        if (it == targets.end()) {
            err = "override target tensor '" + target_name + "' (from '" + ov.weight.raw_name +
                  "') not found in pack";
            return false;
        }
        const OverrideTarget& tgt = it->second;
        if (tgt.shape.empty() || tgt.shape.size() != ov.weight.shape.size()) {
            err = "shape rank mismatch for '" + target_name + "': override " + format_shape(ov.weight.shape) +
                  " vs pack GGUF " + format_shape(tgt.shape);
            return false;
        }
        const size_t rank = tgt.shape.size();
        for (size_t i = 0; i < rank; ++i) {
            // GGUF stores dimensions innermost-first [ne0, ne1, ...]; safetensors stores [rows, cols] = [ne1, ne0].
            if (ov.weight.shape[i] != tgt.shape[rank - 1 - i]) {
                std::vector<uint64_t> expected(tgt.shape.rbegin(), tgt.shape.rend());
                err = "shape mismatch for '" + target_name + "': override has " + format_shape(ov.weight.shape) +
                      ", expected " + format_shape(expected) + " (GGUF " + format_shape(tgt.shape) + ")";
                return false;
            }
        }
        const uint64_t cols = tgt.shape[0];
        uint64_t rows = 1;
        for (size_t i = 1; i < rank; ++i) {
            if (!mul_u64_checked(rows, tgt.shape[i], rows)) {
                err = "target element count overflow for '" + target_name + "'";
                return false;
            }
        }
        uint64_t row_bytes = 0;
        std::string rerr;
        if (!target_row_bytes(tgt.type, cols, row_bytes, rerr)) {
            err = "tensor '" + target_name + "': " + rerr;
            return false;
        }
        uint64_t want_bytes = 0;
        if (!mul_u64_checked(rows, row_bytes, want_bytes) || want_bytes != tgt.bytes) {
            err = "target byte size mismatch for '" + target_name + "': pack has " + std::to_string(tgt.bytes) +
                  " bytes, expected " + std::to_string(want_bytes);
            return false;
        }
    }
    return true;
}

bool quantize_f32_q8_0(const float* src, uint64_t n, uint8_t* dst, std::string& err) {
    if (n % 32 != 0) {
        err = "Q8_0 length must be a multiple of 32";
        return false;
    }
    const uint64_t nb = n / 32;
    for (uint64_t b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float av = std::fabs(x[j]);
            if (av > amax) amax = av;
        }
        const float d = amax / 127.0f;
        const uint16_t d16 = basalt::kernels::f16_from_f32(d);
        if ((d16 & 0x7C00u) == 0x7C00u) {
            err = "Q8_0 scale overflowed fp16";
            return false;
        }
        uint8_t* blk = dst + b * 34;
        std::memcpy(blk, &d16, 2);
        if ((d16 & 0x7FFFu) == 0) {
            std::memset(blk + 2, 0, 32);
            continue;
        }
        const float id = 1.0f / d;
        for (int j = 0; j < 32; ++j) {
            const int q = std::clamp((int) std::round(x[j] * id), -127, 127);
            blk[2 + j] = (uint8_t) (int8_t) q;
        }
    }
    return true;
}

bool quantize_f32_q6_k(const float* src, uint64_t n, uint8_t* dst, std::string& err) {
    if (n % 256 != 0) {
        err = "Q6_K length must be a multiple of 256";
        return false;
    }
    const uint64_t nb = n / 256;
    for (uint64_t b = 0; b < nb; ++b) {
        const float* xb = src + b * 256;
        uint8_t* out = dst + b * 210;
        double sb_scale[16];
        double abs_smax = 0.0;
        double smax = 0.0;

        for (int ib = 0; ib < 16; ++ib) {
            const float* g = xb + ib * 16;
            float amax = 0.0f;
            float mx = 0.0f;
            for (int k = 0; k < 16; ++k) {
                const float av = std::fabs(g[k]);
                if (av > amax) {
                    amax = av;
                    mx = g[k];
                }
            }
            if (amax == 0.0f) {
                sb_scale[ib] = 0.0;
                continue;
            }
            const float start = -32.0f / mx;
            double num = 0.0;
            double den = 0.0;
            for (int k = 0; k < 16; ++k) {
                const double l = std::clamp(std::nearbyint((double) (g[k] * start)), -32.0, 31.0);
                num += (double) g[k] * l;
                den += l * l;
            }
            const double sc = den > 0.0 ? num / den : 0.0;
            sb_scale[ib] = sc;
            const double as = std::fabs(sc);
            if (as > abs_smax) {
                abs_smax = as;
                smax = sc;
            }
        }

        if (abs_smax == 0.0) {
            std::memset(out, 0, 210);
            continue;
        }
        const double d = smax / 127.0;
        const uint16_t d16 = basalt::kernels::f16_from_f32((float) d);
        if ((d16 & 0x7C00u) == 0x7C00u) {
            err = "Q6_K scale overflowed fp16";
            return false;
        }
        if ((d16 & 0x7FFFu) == 0) {
            std::memset(out, 0, 210);
            continue;
        }

        const double d_stored = (double) basalt::kernels::f32_from_f16(d16);
        int8_t sc[16];
        uint8_t L[256];
        for (int ib = 0; ib < 16; ++ib) {
            const int si = std::clamp((int) std::llround(sb_scale[ib] / d), -128, 127);
            sc[ib] = (int8_t) si;
            const double eff = d_stored * (double) sc[ib];
            if (eff == 0.0) {
                std::memset(L + ib * 16, 32, 16);
            } else {
                const double inv_eff = 1.0 / eff;
                const float* g = xb + ib * 16;
                for (int k = 0; k < 16; ++k) {
                    const int q = std::clamp((int) std::llround((double) g[k] * inv_eff), -32, 31);
                    L[ib * 16 + k] = (uint8_t) (q + 32);
                }
            }
        }

        uint8_t* ql = out;
        uint8_t* qh = out + 128;
        for (int j = 0; j < 256; j += 128) {
            for (int l = 0; l < 32; ++l) {
                const uint8_t q1 = L[j + l + 0] & 0x0Fu;
                const uint8_t q2 = L[j + l + 32] & 0x0Fu;
                const uint8_t q3 = L[j + l + 64] & 0x0Fu;
                const uint8_t q4 = L[j + l + 96] & 0x0Fu;
                ql[l + 0] = (uint8_t) (q1 | (q3 << 4));
                ql[l + 32] = (uint8_t) (q2 | (q4 << 4));
                qh[l] = (uint8_t) ((L[j + l + 0] >> 4) | ((L[j + l + 32] >> 4) << 2) |
                                   ((L[j + l + 64] >> 4) << 4) | ((L[j + l + 96] >> 4) << 6));
            }
            ql += 64;
            qh += 32;
        }
        std::memcpy(out + 192, sc, 16);
        std::memcpy(out + 208, &d16, 2);
    }
    return true;
}

bool materialize_weight_override(const WeightOverrideSet& set,
                                 const ResolvedOverride& ov,
                                 const OverrideTarget& target,
                                 std::vector<uint8_t>& out,
                                 std::string& err) {
    if (target.shape.empty() || target.shape.size() != ov.weight.shape.size()) {
        err = "shape mismatch materializing '" + ov.target_name + "'";
        return false;
    }
    const uint64_t cols = target.shape[0];
    uint64_t rows = 1;
    for (size_t i = 1; i < target.shape.size(); ++i) {
        if (!mul_u64_checked(rows, target.shape[i], rows)) {
            err = "element count overflow materializing '" + ov.target_name + "'";
            return false;
        }
    }
    uint64_t dst_row_bytes = 0;
    if (!target_row_bytes(target.type, cols, dst_row_bytes, err)) return false;
    uint64_t want_bytes = 0;
    if (!mul_u64_checked(rows, dst_row_bytes, want_bytes) || want_bytes != target.bytes) {
        err = "target byte size mismatch materializing '" + ov.target_name + "'";
        return false;
    }

    std::vector<uint8_t> raw_weight;
    if (!read_entry_bytes(set, ov.weight, raw_weight, err)) return false;

    std::vector<float> scales_f32;
    uint64_t s_cols = 0;
    if (ov.has_scale) {
        std::vector<uint8_t> raw_scale;
        if (!read_entry_bytes(set, ov.scale, raw_scale, err)) return false;
        const uint64_t s_rows = ov.scale.shape[0];
        s_cols = ov.scale.shape[1];
        const uint64_t s_count = s_rows * s_cols;
        scales_f32.resize((size_t) s_count);
        if (ov.scale.dtype == "F8_E8M0" || ov.scale.dtype == "U8") {
            for (uint64_t i = 0; i < s_count; ++i) {
                const uint8_t e = raw_scale[(size_t) i];
                if (e == 0xFFu) {
                    err = "invalid 0xFF E8M0 NaN scale in '" + ov.scale.raw_name + "'";
                    return false;
                }
                scales_f32[(size_t) i] = e8m0_to_f32(e);
            }
        } else if (ov.scale.dtype == "F32") {
            for (uint64_t i = 0; i < s_count; ++i) {
                float s = 0.0f;
                std::memcpy(&s, raw_scale.data() + i * 4, 4);
                if (!std::isfinite(s)) {
                    err = "non-finite F32 scale in '" + ov.scale.raw_name + "'";
                    return false;
                }
                scales_f32[(size_t) i] = s;
            }
        } else {
            err = "unsupported scale dtype '" + ov.scale.dtype + "'";
            return false;
        }
    }

    out.resize((size_t) target.bytes);
    const uint64_t total_elems = rows * cols;
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const size_t n_threads = (rows > 1 && total_elems >= 65536)
                                 ? std::min<size_t>({(size_t) rows, (size_t) hw, (size_t) 16})
                                 : 1;

    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string first_err;

    auto worker = [&](uint64_t r0, uint64_t r1) {
        std::vector<float> row_f32((size_t) cols);
        std::string local_err;
        for (uint64_t r = r0; r < r1; ++r) {
            if (failed.load(std::memory_order_relaxed)) return;
            if (!decode_row_to_f32(ov, raw_weight.data(), scales_f32.empty() ? nullptr : scales_f32.data(),
                                   s_cols, r, cols, row_f32.data(), local_err) ||
                !encode_row_from_f32(target.type, row_f32.data(), cols, out.data() + r * dst_row_bytes, local_err)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = std::move(local_err);
                }
                return;
            }
        }
    };

    if (n_threads <= 1) {
        worker(0, rows);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_threads);
        const uint64_t base = rows / n_threads;
        const uint64_t rem = rows % n_threads;
        uint64_t cur = 0;
        for (size_t t = 0; t < n_threads; ++t) {
            const uint64_t take = base + (t < rem ? 1 : 0);
            threads.emplace_back(worker, cur, cur + take);
            cur += take;
        }
        for (std::thread& th : threads) th.join();
    }

    if (failed.load(std::memory_order_acquire)) {
        err = first_err;
        out.clear();
        return false;
    }
    return true;
}

}  // namespace basalt::models::deepseek41
