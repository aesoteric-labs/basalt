// src/models/deepseek41/proj_edit.cpp - platform-neutral loader for .npz and .safetensors projection edits.
#include "models/deepseek41/proj_edit.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <string_view>
#include <utility>

namespace basalt::models::deepseek41 {
namespace {

constexpr uint64_t kMaxEditFileBytes = 128ull << 20;
constexpr uint64_t kMaxSafetensorsHeaderBytes = 16ull << 20;
constexpr size_t kMaxNpyHeaderBytes = 64u << 10;
constexpr int kMaxLayersCap = 4096;

uint16_t rd_u16(const uint8_t* p) {
    return (uint16_t) ((uint16_t) p[0] | ((uint16_t) p[1] << 8));
}

uint32_t rd_u32(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

uint64_t rd_u64(const uint8_t* p) {
    return (uint64_t) rd_u32(p) | ((uint64_t) rd_u32(p + 4) << 32);
}

float rd_f32(const uint8_t* p) {
    float v = 0.0f;
    std::memcpy(&v, p, sizeof(float));
    return v;
}

bool ends_with_ci(std::string_view s, std::string_view suffix) {
    if (s.size() < suffix.size()) return false;
    const size_t off = s.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i) {
        if (std::tolower((unsigned char) s[off + i]) != std::tolower((unsigned char) suffix[i])) return false;
    }
    return true;
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    uint64_t sz = 0;
    if (!platform::file_size(path, sz)) {
        err = "cannot stat regular file";
        return false;
    }
    if (sz < 8) {
        err = "file is too small (" + std::to_string(sz) + " bytes)";
        return false;
    }
    if (sz > kMaxEditFileBytes) {
        err = "file exceeds " + std::to_string(kMaxEditFileBytes >> 20) + " MiB limit";
        return false;
    }
    const int fd = platform::open_fd_utf8(path);
    if (fd < 0) {
        err = "cannot open file";
        return false;
    }
    out.resize((size_t) sz);
    const bool ok = platform::pread_all(fd, out.data(), sz, 0);
    platform::close_fd(fd);
    if (!ok) {
        out.clear();
        err = "short read";
        return false;
    }
    return true;
}

bool parse_strict_uint(std::string_view s, int& out) {
    if (s.empty() || s.size() > 9) return false;
    if (s.size() > 1 && s[0] == '0') return false;
    uint64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        v = v * 10 + (uint64_t) (c - '0');
    }
    if (v > (uint64_t) std::numeric_limits<int>::max()) return false;
    out = (int) v;
    return true;
}

// ---- Uncompressed ZIP + NPY (.npz) parser ----

struct ZipSlice {
    size_t offset = 0;
    size_t size = 0;
};

bool parse_uncompressed_zip(const std::vector<uint8_t>& buf, std::map<std::string, ZipSlice>& entries,
                            std::string& err) {
    entries.clear();
    const size_t n = buf.size();
    if (n < 22) {
        err = "truncated ZIP/.npz archive";
        return false;
    }
    // Locate End of Central Directory (PK\x05\x06) scanning backwards within max comment length (65535).
    const size_t max_back = std::min<size_t>(n - 22, 65535);
    size_t eocd = n;
    for (size_t back = 0; back <= max_back; ++back) {
        const size_t pos = n - 22 - back;
        if (rd_u32(buf.data() + pos) == 0x06054b50u) {
            const uint16_t comment_len = rd_u16(buf.data() + pos + 20);
            if ((size_t) comment_len == back) {
                eocd = pos;
                break;
            }
        }
    }
    if (eocd == n) {
        err = "missing ZIP end-of-central-directory record";
        return false;
    }
    // Reject Zip64 EOCD locator immediately preceding EOCD.
    if (eocd >= 20 && rd_u32(buf.data() + eocd - 20) == 0x07064b50u) {
        err = "Zip64 .npz archives are not supported";
        return false;
    }
    const uint16_t disk_num = rd_u16(buf.data() + eocd + 4);
    const uint16_t cd_disk = rd_u16(buf.data() + eocd + 6);
    const uint16_t disk_entries = rd_u16(buf.data() + eocd + 8);
    const uint16_t total_entries = rd_u16(buf.data() + eocd + 10);
    const uint32_t cd_size = rd_u32(buf.data() + eocd + 12);
    const uint32_t cd_offset = rd_u32(buf.data() + eocd + 16);
    if (disk_num == 0xFFFFu || cd_disk == 0xFFFFu || disk_entries == 0xFFFFu || total_entries == 0xFFFFu ||
        cd_size == 0xFFFFFFFFu || cd_offset == 0xFFFFFFFFu) {
        err = "Zip64 .npz archives are not supported";
        return false;
    }
    if (disk_num != 0 || cd_disk != 0 || disk_entries != total_entries) {
        err = "multi-disk ZIP archives are not supported";
        return false;
    }
    if ((uint64_t) cd_offset > eocd || (uint64_t) cd_size > eocd - (uint64_t) cd_offset) {
        err = "corrupt ZIP central directory bounds";
        return false;
    }
    const size_t cd_end = (size_t) cd_offset + (size_t) cd_size;
    size_t pos = (size_t) cd_offset;
    for (uint16_t i = 0; i < total_entries; ++i) {
        if (pos > cd_end || cd_end - pos < 46 || rd_u32(buf.data() + pos) != 0x02014b50u) {
            err = "corrupt ZIP central directory entry";
            return false;
        }
        const uint16_t cd_flags = rd_u16(buf.data() + pos + 8);
        const uint16_t method = rd_u16(buf.data() + pos + 10);
        const uint32_t comp_sz = rd_u32(buf.data() + pos + 20);
        const uint32_t uncomp_sz = rd_u32(buf.data() + pos + 24);
        const uint16_t name_len = rd_u16(buf.data() + pos + 28);
        const uint16_t extra_len = rd_u16(buf.data() + pos + 30);
        const uint16_t comment_len = rd_u16(buf.data() + pos + 32);
        const uint32_t lfh_off = rd_u32(buf.data() + pos + 42);
        const uint64_t rec_len = 46ull + name_len + extra_len + comment_len;
        if (rec_len > cd_end - pos) {
            err = "truncated ZIP central directory entry";
            return false;
        }
        const std::string name(reinterpret_cast<const char*>(buf.data() + pos + 46), name_len);
        pos += (size_t) rec_len;
        if ((cd_flags & 1u) != 0) {
            err = "encrypted .npz entry '" + name + "' is not supported";
            return false;
        }
        if (method != 0) {
            err = "compressed .npz entry '" + name + "' (method " + std::to_string(method) +
                  ") is not supported; save with uncompressed numpy.savez";
            return false;
        }
        if (comp_sz == 0xFFFFFFFFu || uncomp_sz == 0xFFFFFFFFu || lfh_off == 0xFFFFFFFFu) {
            err = "Zip64 .npz entry '" + name + "' is not supported";
            return false;
        }
        if (comp_sz != uncomp_sz) {
            err = "mismatched stored size for .npz entry '" + name + "'";
            return false;
        }
        if ((uint64_t) lfh_off > n || n - (size_t) lfh_off < 30 ||
            rd_u32(buf.data() + lfh_off) != 0x04034b50u) {
            err = "corrupt ZIP local header for '" + name + "'";
            return false;
        }
        const uint16_t l_flags = rd_u16(buf.data() + lfh_off + 6);
        const uint16_t l_method = rd_u16(buf.data() + lfh_off + 8);
        const uint16_t l_name_len = rd_u16(buf.data() + lfh_off + 26);
        const uint16_t l_extra_len = rd_u16(buf.data() + lfh_off + 28);
        if ((l_flags & 1u) != 0) {
            err = "encrypted local header for .npz entry '" + name + "'";
            return false;
        }
        if (l_method != 0) {
            err = "compressed local header for .npz entry '" + name + "'";
            return false;
        }
        const uint64_t data_off = (uint64_t) lfh_off + 30ull + l_name_len + l_extra_len;
        if (data_off > n || (uint64_t) uncomp_sz > n - data_off) {
            err = "out-of-bounds data for .npz entry '" + name + "'";
            return false;
        }
        if (!entries.emplace(name, ZipSlice{(size_t) data_off, (size_t) uncomp_sz}).second) {
            err = "duplicate .npz entry '" + name + "'";
            return false;
        }
    }
    return true;
}

struct NpyArray2D {
    int d0 = 0;
    int d1 = 0;
    bool fortran_order = false;
    const uint8_t* data = nullptr;
};

void skip_ws(std::string_view s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

bool parse_py_string(std::string_view s, size_t& i, std::string& out) {
    skip_ws(s, i);
    if (i >= s.size() || (s[i] != '\'' && s[i] != '"')) return false;
    const char q = s[i++];
    out.clear();
    while (i < s.size() && s[i] != q) {
        if (s[i] == '\\') return false;
        out.push_back(s[i++]);
    }
    if (i >= s.size() || s[i] != q) return false;
    ++i;
    return true;
}

bool parse_npy_2d_f32(const uint8_t* ptr, size_t len, const char* label, NpyArray2D& out, std::string& err) {
    static constexpr uint8_t kMagic[6] = {0x93, 'N', 'U', 'M', 'P', 'Y'};
    if (len < 10 || std::memcmp(ptr, kMagic, 6) != 0) {
        err = std::string(label) + ": invalid .npy magic";
        return false;
    }
    const uint8_t major = ptr[6];
    size_t hdr_off = 0, hdr_len = 0;
    if (major == 1) {
        hdr_off = 10;
        hdr_len = rd_u16(ptr + 8);
    } else if (major == 2 || major == 3) {
        if (len < 12) {
            err = std::string(label) + ": truncated .npy v" + std::to_string(major) + " header";
            return false;
        }
        hdr_off = 12;
        hdr_len = rd_u32(ptr + 8);
    } else {
        err = std::string(label) + ": unsupported .npy version " + std::to_string(major);
        return false;
    }
    if (hdr_len == 0 || hdr_len > kMaxNpyHeaderBytes || hdr_len > len - hdr_off) {
        err = std::string(label) + ": invalid or truncated .npy header";
        return false;
    }
    const std::string_view hdr(reinterpret_cast<const char*>(ptr + hdr_off), hdr_len);
    size_t i = 0;
    skip_ws(hdr, i);
    if (i >= hdr.size() || hdr[i] != '{') {
        err = std::string(label) + ": malformed .npy header dict";
        return false;
    }
    ++i;
    bool got_descr = false, got_order = false, got_shape = false;
    bool closed = false;
    bool need_comma = false;
    std::string descr;
    bool fortran = false;
    int d0 = 0, d1 = 0;
    while (i < hdr.size()) {
        skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == '}') {
            ++i;
            closed = true;
            break;
        }
        if (need_comma) {
            if (i >= hdr.size() || hdr[i] != ',') {
                err = std::string(label) + ": expected ',' or '}' in .npy header";
                return false;
            }
            ++i;
            skip_ws(hdr, i);
            if (i < hdr.size() && hdr[i] == '}') {
                ++i;
                closed = true;
                break;
            }
        }
        std::string key;
        if (!parse_py_string(hdr, i, key)) {
            err = std::string(label) + ": malformed key in .npy header";
            return false;
        }
        skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] != ':') {
            err = std::string(label) + ": expected ':' in .npy header";
            return false;
        }
        ++i;
        skip_ws(hdr, i);
        if (key == "descr") {
            if (got_descr) {
                err = std::string(label) + ": duplicate 'descr' key in .npy header";
                return false;
            }
            if (!parse_py_string(hdr, i, descr)) {
                err = std::string(label) + ": invalid descr in .npy header";
                return false;
            }
            got_descr = true;
        } else if (key == "fortran_order") {
            if (got_order) {
                err = std::string(label) + ": duplicate 'fortran_order' key in .npy header";
                return false;
            }
            if (hdr.substr(i, 4) == "True") {
                fortran = true;
                i += 4;
            } else if (hdr.substr(i, 5) == "False") {
                fortran = false;
                i += 5;
            } else {
                err = std::string(label) + ": invalid fortran_order in .npy header";
                return false;
            }
            got_order = true;
        } else if (key == "shape") {
            if (got_shape) {
                err = std::string(label) + ": duplicate 'shape' key in .npy header";
                return false;
            }
            if (i >= hdr.size() || hdr[i] != '(') {
                err = std::string(label) + ": invalid shape tuple in .npy header";
                return false;
            }
            ++i;
            std::vector<int> dims;
            for (;;) {
                skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == ')') {
                    ++i;
                    break;
                }
                if (dims.size() >= 2) {
                    err = std::string(label) + ": expected 2D array in .npy shape";
                    return false;
                }
                const size_t start = i;
                while (i < hdr.size() && hdr[i] >= '0' && hdr[i] <= '9') ++i;
                int dim = 0;
                if (!parse_strict_uint(hdr.substr(start, i - start), dim) || dim <= 0) {
                    err = std::string(label) + ": invalid dimension in .npy shape";
                    return false;
                }
                dims.push_back(dim);
                skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == ',') {
                    ++i;
                    continue;
                }
                if (i < hdr.size() && hdr[i] == ')') {
                    ++i;
                    break;
                }
                err = std::string(label) + ": malformed shape tuple in .npy header";
                return false;
            }
            if (dims.size() != 2) {
                err = std::string(label) + ": expected 2D array, got " + std::to_string(dims.size()) + "D";
                return false;
            }
            d0 = dims[0];
            d1 = dims[1];
            got_shape = true;
        } else {
            err = std::string(label) + ": unexpected .npy header key '" + key + "'";
            return false;
        }
        need_comma = true;
    }
    if (!closed) {
        err = std::string(label) + ": unclosed .npy header dict";
        return false;
    }
    skip_ws(hdr, i);
    if (i != hdr.size()) {
        err = std::string(label) + ": trailing garbage after .npy header dict";
        return false;
    }
    if (!got_descr || !got_order || !got_shape) {
        err = std::string(label) + ": incomplete .npy header";
        return false;
    }
    if (descr != "<f4" && descr != "=f4") {
        err = std::string(label) + ": expected dtype '<f4', got '" + descr + "'";
        return false;
    }
    const uint64_t expected_bytes = (uint64_t) d0 * (uint64_t) d1 * 4ull;
    const size_t data_off = hdr_off + hdr_len;
    if (len - data_off != expected_bytes) {
        err = std::string(label) + ": payload size mismatch (got " + std::to_string(len - data_off) + ", expected " +
              std::to_string(expected_bytes) + ")";
        return false;
    }
    out = {d0, d1, fortran, ptr + data_off};
    return true;
}

bool load_npz(const std::vector<uint8_t>& buf, int expected_layers, int expected_embd, ProjEditHost& out,
              std::string& err) {
    std::map<std::string, ZipSlice> entries;
    if (!parse_uncompressed_zip(buf, entries, err)) return false;
    auto it_q = entries.find("Q.npy");
    auto it_s = entries.find("scales.npy");
    if (it_q == entries.end()) {
        err = ".npz archive is missing Q.npy";
        return false;
    }
    if (it_s == entries.end()) {
        err = ".npz archive is missing scales.npy";
        return false;
    }
    NpyArray2D q{}, sc{};
    if (!parse_npy_2d_f32(buf.data() + it_q->second.offset, it_q->second.size, "Q.npy", q, err)) return false;
    if (!parse_npy_2d_f32(buf.data() + it_s->second.offset, it_s->second.size, "scales.npy", sc, err)) return false;

    const int D = q.d0;
    const int r = q.d1;
    const int L = sc.d0;
    if (r < 1 || r > kProjEditMaxRank) {
        err = "Q.npy rank " + std::to_string(r) + " out of supported range [1, " + std::to_string(kProjEditMaxRank) + "]";
        return false;
    }
    if (expected_embd > 0 && D != expected_embd) {
        err = "Q.npy embedding dim " + std::to_string(D) + " does not match model n_embd " + std::to_string(expected_embd);
        return false;
    }
    if (sc.d1 != 2) {
        err = "scales.npy must have shape (n_layers, 2), got (" + std::to_string(sc.d0) + ", " +
              std::to_string(sc.d1) + ")";
        return false;
    }
    if (L <= 0 || L > kMaxLayersCap) {
        err = "scales.npy layer count " + std::to_string(L) + " out of range";
        return false;
    }
    if (expected_layers > 0 && L != expected_layers) {
        err = "scales.npy layer count " + std::to_string(L) + " does not match model n_layers " +
              std::to_string(expected_layers);
        return false;
    }

    out = {};
    out.n_layers = L;
    out.n_embd = D;
    out.shared_basis = true;
    out.n_bases = 1;
    out.min_rank = r;
    out.max_rank = r;
    out.bases.resize((size_t) r * (size_t) D);
    out.basis_offset = {0};
    out.basis_rank = {r};
    out.layer_basis.assign((size_t) L, 0);
    out.scale_wo_b.resize((size_t) L, 0.0f);
    out.scale_shexp.resize((size_t) L, 0.0f);

    // Convert Q (D, r) into column-major [r][D] and verify every value is finite.
    for (int k = 0; k < r; ++k) {
        for (int i = 0; i < D; ++i) {
            const size_t src_idx = q.fortran_order ? ((size_t) k * (size_t) D + (size_t) i)
                                                   : ((size_t) i * (size_t) r + (size_t) k);
            const float v = rd_f32(q.data + src_idx * 4);
            if (!std::isfinite(v)) {
                err = "Q.npy contains non-finite value";
                return false;
            }
            out.bases[(size_t) k * (size_t) D + (size_t) i] = v;
        }
    }

    for (int il = 0; il < L; ++il) {
        const size_t idx0 = sc.fortran_order ? (size_t) il : (size_t) il * 2;
        const size_t idx1 = sc.fortran_order ? ((size_t) L + (size_t) il) : ((size_t) il * 2 + 1);
        const float s0 = rd_f32(sc.data + idx0 * 4);
        const float s1 = rd_f32(sc.data + idx1 * 4);
        if (!std::isfinite(s0) || !std::isfinite(s1)) {
            err = "scales.npy contains non-finite value at layer " + std::to_string(il);
            return false;
        }
        out.scale_wo_b[(size_t) il] = s0;
        out.scale_shexp[(size_t) il] = s1;
        if (s0 != 0.0f) ++out.active_wo_b;
        if (s1 != 0.0f) ++out.active_shexp;
    }
    if (out.active_wo_b == 0 && out.active_shexp == 0) {
        err = "projection edit has zero non-zero strengths";
        return false;
    }
    return true;
}

// ---- Safetensors (.safetensors) parser ----

struct StTensor {
    int rank = 0;
    int dim0 = 0;
    size_t offset = 0;
    size_t bytes = 0;
};

bool read_st_meta(const core::Json& val, uint64_t payload_bytes, std::vector<uint64_t>& shape, uint64_t& lo,
                  uint64_t& hi, std::string& err, const std::string& name) {
    if (!val.is_object()) {
        err = "malformed safetensors entry '" + name + "'";
        return false;
    }
    const core::Json* dt = val.get("dtype");
    const core::Json* sh = val.get("shape");
    const core::Json* off = val.get("data_offsets");
    if (!dt || !dt->is_string() || dt->s != "F32") {
        err = "tensor '" + name + "' must have dtype F32";
        return false;
    }
    if (!sh || !sh->is_array() || sh->count != sh->items.size()) {
        err = "tensor '" + name + "' has invalid shape";
        return false;
    }
    if (!off || !off->is_array() || off->count != 2 || off->items.size() != 2 ||
        off->items[0].type != core::Json::Type::Int || off->items[0].neg ||
        off->items[1].type != core::Json::Type::Int || off->items[1].neg) {
        err = "tensor '" + name + "' has invalid data_offsets";
        return false;
    }
    lo = off->items[0].u64();
    hi = off->items[1].u64();
    if (lo > hi || hi > payload_bytes) {
        err = "tensor '" + name + "' data_offsets out of file bounds";
        return false;
    }
    shape.clear();
    uint64_t elems = 1;
    for (const core::Json& d : sh->items) {
        if (d.type != core::Json::Type::Int || d.neg) {
            err = "tensor '" + name + "' has negative or non-integer dimension";
            return false;
        }
        const uint64_t dv = d.u64();
        shape.push_back(dv);
        if (dv > 0 && elems > std::numeric_limits<uint64_t>::max() / dv) {
            err = "tensor '" + name + "' element count overflow";
            return false;
        }
        elems *= dv;
    }
    if (elems > std::numeric_limits<uint64_t>::max() / 4ull || hi - lo != elems * 4ull) {
        err = "tensor '" + name + "' byte length does not match F32 shape";
        return false;
    }
    return true;
}

bool load_safetensors(const std::vector<uint8_t>& buf, int expected_layers, int expected_embd, ProjEditHost& out,
                      std::string& err) {
    if (buf.size() < 8) {
        err = "truncated safetensors file";
        return false;
    }
    const uint64_t hdr_len = rd_u64(buf.data());
    if (hdr_len == 0 || hdr_len > kMaxSafetensorsHeaderBytes || hdr_len > buf.size() - 8) {
        err = "invalid safetensors header length";
        return false;
    }
    const char* hdr_ptr = reinterpret_cast<const char*>(buf.data() + 8);
    core::Json root;
    std::string jerr;
    if (!core::parse_json(hdr_ptr, (size_t) hdr_len, root, jerr) || !root.is_object()) {
        err = "malformed safetensors JSON header: " + (jerr.empty() ? "root must be an object" : jerr);
        return false;
    }

    const size_t data_base = 8 + (size_t) hdr_len;
    const uint64_t payload_bytes = buf.size() - data_base;

    bool has_shared_basis = false;
    StTensor shared_basis{};
    std::map<int, StTensor> layer_bases;
    std::map<int, float> wo_b_scales;
    std::map<int, float> shexp_scales;
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    int max_layer = -1;
    int inferred_embd = expected_embd;

    for (const auto& [name, val] : root.members) {
        if (name == "__metadata__") continue;
        std::vector<uint64_t> shape;
        uint64_t lo = 0, hi = 0;
        if (!read_st_meta(val, payload_bytes, shape, lo, hi, err, name)) return false;
        if (lo < hi) spans.emplace_back(lo, hi);
        const size_t abs_off = data_base + (size_t) lo;

        const std::string_view sv(name);
        if (sv == "basis" || sv.rfind("basis.layer", 0) == 0) {
            if (shape.size() != 2 || shape[0] == 0 || shape[0] > (uint64_t) std::numeric_limits<int>::max() ||
                shape[1] < 1 || shape[1] > (uint64_t) kProjEditMaxRank) {
                err = "basis tensor '" + name + "' must have shape [D, r] with 1 <= r <= " +
                      std::to_string(kProjEditMaxRank);
                return false;
            }
            const int D = (int) shape[0];
            const int r = (int) shape[1];
            if (inferred_embd > 0 && D != inferred_embd) {
                err = "basis tensor '" + name + "' embedding dim " + std::to_string(D) + " does not match " +
                      std::to_string(inferred_embd);
                return false;
            }
            inferred_embd = D;
            const StTensor t{r, D, abs_off, (size_t) (hi - lo)};
            if (sv == "basis") {
                has_shared_basis = true;
                shared_basis = t;
            } else {
                int il = -1;
                if (!parse_strict_uint(sv.substr(11), il) || il < 0 || il >= kMaxLayersCap) {
                    err = "invalid layer index in tensor '" + name + "'";
                    return false;
                }
                if (expected_layers > 0 && il >= expected_layers) {
                    err = "tensor '" + name + "' layer " + std::to_string(il) +
                          " out of range for model n_layers " + std::to_string(expected_layers);
                    return false;
                }
                max_layer = std::max(max_layer, il);
                layer_bases[il] = t;
            }
            continue;
        }

        if (sv.rfind("strength.layer", 0) == 0) {
            const std::string_view rest = sv.substr(14);
            const size_t dot = rest.find('.');
            int il = -1;
            if (dot == std::string_view::npos || !parse_strict_uint(rest.substr(0, dot), il) || il < 0 ||
                il >= kMaxLayersCap) {
                err = "invalid layer index in strength tensor '" + name + "'";
                return false;
            }
            if (expected_layers > 0 && il >= expected_layers) {
                err = "tensor '" + name + "' layer " + std::to_string(il) +
                      " out of range for model n_layers " + std::to_string(expected_layers);
                return false;
            }
            const std::string_view target = rest.substr(dot + 1);
            if (target != "attn.wo_b" && target != "ffn.shared_experts.w2") {
                err = "unsupported strength target in tensor '" + name + "'";
                return false;
            }
            const bool shape_ok = shape.empty() || (shape.size() == 1 && shape[0] == 1);
            if (!shape_ok || hi - lo != 4) {
                err = "strength tensor '" + name + "' must have shape [] or [1]";
                return false;
            }
            const float s = rd_f32(buf.data() + abs_off);
            if (!std::isfinite(s)) {
                err = "strength tensor '" + name + "' is non-finite";
                return false;
            }
            max_layer = std::max(max_layer, il);
            if (target == "attn.wo_b") wo_b_scales[il] = s;
            else shexp_scales[il] = s;
            continue;
        }

        err = "unrecognized safetensors key '" + name + "'";
        return false;
    }

    // Reject overlapping/aliased tensor byte spans (safetensors spec forbids aliasing and prevents amplification).
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i - 1].second > spans[i].first) {
            err = "overlapping safetensors data_offsets";
            return false;
        }
    }

    if (!has_shared_basis && layer_bases.empty()) {
        err = "safetensors edit contains no basis tensors";
        return false;
    }
    if (inferred_embd <= 0) {
        err = "safetensors edit has invalid embedding dimension";
        return false;
    }
    const int L = expected_layers > 0 ? expected_layers : (max_layer + 1);
    if (L <= 0) {
        err = "safetensors edit contains no layer strengths";
        return false;
    }

    out = {};
    out.n_layers = L;
    out.n_embd = inferred_embd;
    out.shared_basis = has_shared_basis && layer_bases.empty();
    out.scale_wo_b.assign((size_t) L, 0.0f);
    out.scale_shexp.assign((size_t) L, 0.0f);
    out.layer_basis.assign((size_t) L, -1);

    for (const auto& [il, s] : wo_b_scales) {
        out.scale_wo_b[(size_t) il] = s;
        if (s != 0.0f) ++out.active_wo_b;
    }
    for (const auto& [il, s] : shexp_scales) {
        out.scale_shexp[(size_t) il] = s;
        if (s != 0.0f) ++out.active_shexp;
    }
    if (out.active_wo_b == 0 && out.active_shexp == 0) {
        err = "projection edit has zero non-zero strengths";
        return false;
    }

    auto append_basis = [&](const StTensor& t, const std::string& label) -> int {
        const int slot = (int) out.basis_offset.size();
        const size_t off = out.bases.size();
        const int D = t.dim0;
        const int r = t.rank;
        const uint64_t add_elems = (uint64_t) r * (uint64_t) D;
        const uint64_t new_bytes = ((uint64_t) off + add_elems) * sizeof(float);
        if (new_bytes > kMaxEditFileBytes) {
            err = "cumulative basis storage exceeds " + std::to_string(kMaxEditFileBytes >> 20) + " MiB limit";
            return -1;
        }
        out.bases.resize(off + (size_t) add_elems);
        const uint8_t* src = buf.data() + t.offset;
        // Safetensors stores [D, r] in C-order (row-major); transpose to column-major [r][D].
        for (int i = 0; i < D; ++i) {
            for (int k = 0; k < r; ++k) {
                const float v = rd_f32(src + ((size_t) i * (size_t) r + (size_t) k) * 4);
                if (!std::isfinite(v)) {
                    err = "basis tensor '" + label + "' contains non-finite value";
                    return -1;
                }
                out.bases[off + (size_t) k * (size_t) D + (size_t) i] = v;
            }
        }
        out.basis_offset.push_back(off);
        out.basis_rank.push_back(r);
        out.min_rank = out.min_rank == 0 ? r : std::min(out.min_rank, r);
        out.max_rank = std::max(out.max_rank, r);
        return slot;
    };

    int shared_slot = -1;
    if (has_shared_basis) {
        shared_slot = append_basis(shared_basis, "basis");
        if (shared_slot < 0) return false;
        std::fill(out.layer_basis.begin(), out.layer_basis.end(), shared_slot);
    }
    for (const auto& [il, t] : layer_bases) {
        const int slot = append_basis(t, "basis.layer" + std::to_string(il));
        if (slot < 0) return false;
        out.layer_basis[(size_t) il] = slot;
    }
    out.n_bases = (int) out.basis_offset.size();

    for (int il = 0; il < L; ++il) {
        if ((out.scale_wo_b[(size_t) il] != 0.0f || out.scale_shexp[(size_t) il] != 0.0f) &&
            out.layer_basis[(size_t) il] < 0) {
            err = "layer " + std::to_string(il) + " has non-zero strength but no basis";
            return false;
        }
    }
    return true;
}

void compute_orthonormality(ProjEditHost& h) {
    double max_norm_err = 0.0;
    double max_orth_err = 0.0;
    const int D = h.n_embd;
    for (int b = 0; b < h.n_bases; ++b) {
        const int r = h.basis_rank[(size_t) b];
        const size_t off = h.basis_offset[(size_t) b];
        for (int k = 0; k < r; ++k) {
            double n2 = 0.0;
            for (int i = 0; i < D; ++i) {
                const double v = h.bases[off + (size_t) k * (size_t) D + (size_t) i];
                n2 += v * v;
            }
            max_norm_err = std::max(max_norm_err, std::abs(std::sqrt(n2) - 1.0));
            for (int k2 = k + 1; k2 < r; ++k2) {
                double dot = 0.0;
                for (int i = 0; i < D; ++i) {
                    dot += (double) h.bases[off + (size_t) k * (size_t) D + (size_t) i] *
                           (double) h.bases[off + (size_t) k2 * (size_t) D + (size_t) i];
                }
                max_orth_err = std::max(max_orth_err, std::abs(dot));
            }
        }
    }
    h.max_norm_err = max_norm_err;
    h.max_orth_err = max_orth_err;
}

}  // namespace

bool load_proj_edit(const std::string& path, int expected_layers, int expected_embd, ProjEditHost& out,
                    std::string& err) {
    out = {};
    if (path.empty()) {
        err = "empty path";
        return false;
    }
    std::vector<uint8_t> buf;
    if (!read_file_bytes(path, buf, err)) return false;

    const bool is_zip_magic = buf.size() >= 4 && buf[0] == 'P' && buf[1] == 'K' &&
                              ((buf[2] == 0x03 && buf[3] == 0x04) || (buf[2] == 0x05 && buf[3] == 0x06));
    bool ok = false;
    if (is_zip_magic) {
        ok = load_npz(buf, expected_layers, expected_embd, out, err);
    } else if (ends_with_ci(path, ".npz")) {
        err = "file has .npz extension but lacks ZIP magic bytes";
        return false;
    } else {
        ok = load_safetensors(buf, expected_layers, expected_embd, out, err);
    }
    if (ok) compute_orthonormality(out);
    return ok;
}

}  // namespace basalt::models::deepseek41
