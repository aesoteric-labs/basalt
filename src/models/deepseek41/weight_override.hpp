// src/models/deepseek41/weight_override.hpp - load-time dense tensor overrides from safetensors files.
//
// Reads a single .safetensors file or a directory of .safetensors files (in sorted filename order), maps Hugging Face
// DeepSeek-V4.1 or direct GGUF dense tensor names, pairs F8_E4M3 weights with their companion block scales, validates
// every entry fail-closed against the pack's dense tensors, and converts/quantizes directly into host buffers ready for
// upload to VRAM while keeping the .basalt pack read-only on disk.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

/// Target dense tensor layout in VRAM (post-widening when the loader widens BF16 routers to F32).
struct OverrideTarget {
    int type = 0;                   ///< ggml type id: 0 (F32), 1 (F16), 8 (Q8_0), 14 (Q6_K), 30 (BF16)
    std::vector<uint64_t> shape;    ///< GGUF order, innermost dimension first: [ne0] or [ne0, ne1, ...]
    uint64_t bytes = 0;             ///< exact VRAM byte size
};

/// Parsed metadata for a single tensor entry inside one safetensors file.
struct SafetensorsEntry {
    int file_index = -1;            ///< index into WeightOverrideSet::files
    std::string raw_name;           ///< key in the safetensors JSON header
    std::string dtype;              ///< F32, F16, BF16, F8_E4M3, F8_E8M0, or U8
    std::vector<uint64_t> shape;    ///< safetensors / row-major order, outermost dimension first
    uint64_t file_offset = 0;       ///< absolute byte offset in the file (8 + header_len + lo)
    uint64_t bytes = 0;             ///< payload byte length (hi - lo)
};

/// A resolved dense tensor override with its optional companion FP8 block-scale tensor.
struct ResolvedOverride {
    std::string target_name;        ///< canonical GGUF dense tensor name
    SafetensorsEntry weight;        ///< source weight tensor entry
    bool has_scale = false;         ///< true when weight.dtype == "F8_E4M3"
    SafetensorsEntry scale;         ///< companion scale tensor entry (valid when has_scale)
    int scale_block = 0;            ///< 2D block size (32 or 128) when has_scale
};

/// Parsed, validated collection of safetensors overrides ready to check against a pack and materialize.
struct WeightOverrideSet {
    std::vector<std::string> files;                        ///< sorted safetensors file paths
    std::map<std::string, SafetensorsEntry> raw_tensors;   ///< all validated entries across files
    std::map<std::string, ResolvedOverride> overrides;     ///< resolved overrides keyed by canonical GGUF name
};

/// Maps a supported HF DeepSeek-V4.1 tensor name to its GGUF dense tensor name; returns `name` unchanged otherwise.
std::string map_override_tensor_name(const std::string& name);

/// Opens `path` (a single .safetensors file or a directory of .safetensors files in sorted filename order), validates
/// safetensors headers, offsets, non-overlapping spans, dtypes, and duplicate keys across files, and pairs F8_E4M3
/// weights with companion scale tensors.
bool open_weight_overrides(const std::string& path, WeightOverrideSet& out, std::string& err);

/// Validates every override in `set` against the pack's target dense tensors (existence, non-file-backed, supported
/// target dtype, reversed GGUF/safetensors shape parity, block alignment, and exact byte count).
bool validate_weight_overrides(const WeightOverrideSet& set,
                               const std::map<std::string, OverrideTarget>& targets,
                               std::string& err);

/// Reads the source bytes of `ov` (and its scale tensor, if any) through `basalt::platform`, rejects NaN/Inf weights
/// and 0xFF E8M0 scales, and converts/quantizes in parallel into `out` (sized to `target.bytes`) for `target.type`.
bool materialize_weight_override(const WeightOverrideSet& set,
                                 const ResolvedOverride& ov,
                                 const OverrideTarget& target,
                                 std::vector<uint8_t>& out,
                                 std::string& err);

/// Quantizes `n` finite floats (multiple of 32) into ggml Q8_0 blocks (34 bytes per 32 elements), matching ggml
/// `quantize_row_q8_0_ref` with a subnormal `d16 == 0` guard.
bool quantize_f32_q8_0(const float* src, uint64_t n, uint8_t* dst, std::string& err);

/// Quantizes `n` finite floats (multiple of 256) into ggml Q6_K super-blocks (210 bytes per 256 elements) with a
/// subnormal `d16 == 0` guard.
bool quantize_f32_q6_k(const float* src, uint64_t n, uint8_t* dst, std::string& err);

}  // namespace basalt::models::deepseek41
