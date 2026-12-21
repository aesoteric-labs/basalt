// include/basalt/kernels/vhead_cert.hpp - per-column 2-bit verify-head tail-mass summary and conservative
// empirical-moment top-p / min-p sufficiency certificate shared by vhead_score, q6k_vhead, q80_vhead,
// sampler_vhead_topp, and CPU unit tests.
#pragma once

#include <cmath>
#include <cstdint>

namespace basalt::kernels {

#if defined(__CUDACC__)
#define BASALT_VHEAD_HD __host__ __device__ __forceinline__
#else
#define BASALT_VHEAD_HD inline
#endif

/// Maximum exact candidates kept by the compact certified top-p sampler (matches kSamplerNarrowMax).
inline constexpr int kVheadTopPCandMax = 64;

/// Per-column screening and rescoring summary produced by `q6k_vhead` / `q80_vhead` inside `VScratch`.
struct alignas(8) VheadColCert {
    float thr;              ///< screening threshold: rescored iff !(y_approx < thr)
    float m_ref;            ///< upper edge of highest non-empty proxy histogram bin (shift reference for z_*)
    float max_pruned_proxy; ///< exact max_{r in pruned} y_approx[r] (-inf when n_pruned == 0)
    float max_pos_err;      ///< max_{r in rescored} max(0, y_exact[r] - y_approx[r])
    double z_rescored;      ///< sum_{r in rescored} exp((double) y_exact[r] - (double) m_ref)
    double z_pruned;        ///< sum_{r in pruned}   exp((double) y_approx[r] - (double) m_ref)
    double sum_err;         ///< sum_{r in rescored} (y_exact[r] - y_approx[r])
    double sum_sq_err;      ///< sum_{r in rescored} (y_exact[r] - y_approx[r])^2
    uint32_t n_pruned;      ///< count of pruned rows (y_approx < thr)
    uint32_t n_rescored;    ///< count of rescored rows (!(y_approx < thr))
    uint32_t overflow;      ///< non-zero when any logit was non-finite or |y - m_ref| > 500 -> force fallback
    uint32_t pad;
};
static_assert(sizeof(VheadColCert) == 64, "VheadColCert layout must stay compact and 8-byte aligned");

namespace vhead_cert_detail {

BASALT_VHEAD_HD bool is_finite_f(float x) {
#if defined(__CUDA_ARCH__)
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}
BASALT_VHEAD_HD bool is_finite_d(double x) {
#if defined(__CUDA_ARCH__)
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}
BASALT_VHEAD_HD float neg_inf_f() {
#if defined(__CUDA_ARCH__)
    return __int_as_float(0xff800000);
#else
    return -INFINITY;
#endif
}

}  // namespace vhead_cert_detail

/// Computes conservative empirical-moment pruned-tail upper bounds `(max_pruned_ub, z_tail_ub)` and exact rescored
/// partition sum `z_cand_out` (shifted to `m_cand`) from a column's `VheadColCert`. Returns false if the column
/// cannot be certified (overflow, zero rescored rows, insufficient rescored sample size `< 32` when rows were pruned,
/// or non-finite inputs).
BASALT_VHEAD_HD bool vhead_cert_bounds(const VheadColCert& c, float m_cand, double& z_cand_out, float& max_pruned_ub,
                                       double& z_tail_ub) {
    if (c.overflow != 0u || c.n_rescored == 0u || !vhead_cert_detail::is_finite_f(m_cand) ||
        !vhead_cert_detail::is_finite_f(c.m_ref))
        return false;
    const double shift = (double) c.m_ref - (double) m_cand;
    if (!vhead_cert_detail::is_finite_d(shift) || shift > 500.0 || shift < -500.0) return false;
    const double scale = exp(shift);
    const double z_cand = c.z_rescored * scale;
    if (!vhead_cert_detail::is_finite_d(z_cand) || !(z_cand > 0.0)) return false;
    z_cand_out = z_cand;

    if (c.n_pruned == 0u) {
        max_pruned_ub = vhead_cert_detail::neg_inf_f();
        z_tail_ub = 0.0;
        return true;
    }
    if (c.n_rescored < 32u) return false;
    if (!vhead_cert_detail::is_finite_f(c.max_pruned_proxy)) {
        // Every pruned row was -inf: zero tail mass and no pruned row can enter the nucleus.
        if (c.max_pruned_proxy < 0.0f) {
            max_pruned_ub = vhead_cert_detail::neg_inf_f();
            z_tail_ub = 0.0;
            return true;
        }
        return false;
    }
    if (!vhead_cert_detail::is_finite_f(c.max_pos_err) || !vhead_cert_detail::is_finite_d(c.sum_err) ||
        !vhead_cert_detail::is_finite_d(c.sum_sq_err) || !vhead_cert_detail::is_finite_d(c.z_pruned) ||
        c.z_pruned < 0.0 || c.sum_sq_err < 0.0)
        return false;

    const double inv_nr = 1.0 / (double) c.n_rescored;
    const double rms_err = sqrt(c.sum_sq_err * inv_nr);
    const double mean_pos = c.sum_err > 0.0 ? c.sum_err * inv_nr : 0.0;
    // Conservative single-row error margin: at least VDELTA (4.0), 1.25x observed max positive error, and
    // mean_pos + 5 * rms_err so no pruned token can overtake a nucleus token above max_pruned_ub.
    double delta_order = 4.0;
    const double d_max = 1.25 * (double) c.max_pos_err;
    const double d_sig = mean_pos + 5.0 * rms_err;
    if (d_max > delta_order) delta_order = d_max;
    if (d_sig > delta_order) delta_order = d_sig;
    if (!vhead_cert_detail::is_finite_d(delta_order) || delta_order > 100.0) return false;

    max_pruned_ub = c.max_pruned_proxy + (float) delta_order;
    if (!vhead_cert_detail::is_finite_f(max_pruned_ub)) return false;

    // Account for __expf relative precision (< 1e-6) and FP32 FTZ underflow floor (< 2e-38 in the m_ref frame)
    // before scaling from the m_ref frame to the m_cand frame.
    const double z_pruned_cand = (c.z_pruned * 1.0001 + (double) c.n_pruned * 2e-38) * scale;
    if (!vhead_cert_detail::is_finite_d(z_pruned_cand)) return false;

    // Empirical moment + Bernstein tail-mass bound plus single-outlier cushion, capped by the per-row worst-case
    // proxy-sum and rectangle bounds.
    const double m1_arg = mean_pos + 0.5 * rms_err * rms_err;
    const double m2_arg = 2.0 * mean_pos + 2.0 * rms_err * rms_err;
    const double ub_diff = (double) max_pruned_ub - (double) m_cand;
    const double px_diff = (double) c.max_pruned_proxy - (double) m_cand;
    if (ub_diff > 500.0 || m2_arg > 500.0) return false;

    const double exp_ub = exp(ub_diff);
    const double z_rect = (double) c.n_pruned * exp_ub;
    const double z_row_worst = exp(delta_order) * z_pruned_cand;
    double z_worst = z_row_worst < z_rect ? z_row_worst : z_rect;

    const double m1 = exp(m1_arg);
    const double m2 = exp(m2_arg);
    const double w_max = px_diff > -700.0 ? exp(px_diff) : 0.0;
    const double var_ub = w_max * z_pruned_cand * m2;
    const double std_ub = var_ub > 0.0 ? sqrt(var_ub) : 0.0;
    const double z_stat = 2.0 * m1 * z_pruned_cand + 6.0 * std_ub + exp_ub;

    z_tail_ub = z_stat < z_worst ? z_stat : z_worst;
    return vhead_cert_detail::is_finite_d(z_tail_ub) && z_tail_ub >= 0.0;
}

/// Two-sided top-p / min-p nucleus sufficiency certificate over the top `n_cand` exact-rescored candidates sorted in
/// selection order (`cand_logits[0]` is `m_cand`, `cand_exps[i] = exp((double)cand_logits[i] - m_cand)`). Exact when
/// `(max_pruned_ub, z_tail_ub)` bound the pruned tail (as calibrated conservatively from each column's rescored
/// empirical residuals by `vhead_cert_bounds`), in which case the surviving prefix is `cand[0 .. n_keep_out)`.
BASALT_VHEAD_HD bool vhead_topp_certify(const float* cand_logits, const double* cand_exps, int n_cand, double z_cand,
                                        double z_tail_ub, float max_pruned_ub, float top_p, float min_p, int min_keep,
                                        int& n_keep_out) {
    n_keep_out = 0;
    if (n_cand <= 0 || !vhead_cert_detail::is_finite_f(cand_logits[0])) return false;
    const float ninf = vhead_cert_detail::neg_inf_f();
    const float m_cand = cand_logits[0];
    if (!(m_cand > ninf) || !(m_cand > max_pruned_ub)) return false;
    if (!vhead_cert_detail::is_finite_d(z_cand) || !(z_cand > 0.0) || !vhead_cert_detail::is_finite_d(z_tail_ub) ||
        z_tail_ub < 0.0)
        return false;

    int n_live = 0;
    while (n_live < n_cand && cand_logits[n_live] > ninf) ++n_live;
    if (n_live <= 0) return false;

    // Sanity check: exact partial sum over top candidates cannot exceed total exact rescored mass.
    double s_live = 0.0;
    for (int i = 0; i < n_live; ++i) s_live += cand_exps[i];
    if (!(s_live <= z_cand * (1.0 + 1e-9))) return false;

    // Compute min_p threshold and first excluded index `b` within [0, n_live).
    const bool use_min_p = min_p > 0.0f;
    float min_p_thresh = ninf;
    int b = n_live;
    bool b_found = false;
    if (use_min_p) {
        if (min_p > 1.0f) return false;
        min_p_thresh = m_cand + logf(min_p);
        for (int i = 0; i < n_live; ++i) {
            if (cand_logits[i] < min_p_thresh) {
                b = i;
                b_found = true;
                break;
            }
        }
        if (b_found && b == 0) return false;
    }

    if (top_p < 1.0f) {
        if (top_p < 0.0f) return false;
        // Widen the sandwich slightly (+/-1e-11) to absorb FP64 reduction-order differences vs sample_wide.
        const double thr_lo = (double) top_p * z_cand * (1.0 - 1e-11);
        const double thr_hi = (double) top_p * (z_cand + z_tail_ub) * (1.0 + 1e-11);
        int cut_lo = -1;
        int cut_hi = -1;
        double cum = 0.0;
        for (int i = 0; i < n_live; ++i) {
            cum += cand_exps[i];
            if (cut_lo < 0 && cum >= thr_lo) cut_lo = i + 1;
            if (cut_hi < 0 && cum >= thr_hi) cut_hi = i + 1;
        }
        if (cut_lo > 0 && cut_lo < min_keep) cut_lo = min_keep;
        if (cut_hi > 0 && cut_hi < min_keep) cut_hi = min_keep;

        // If min_p cuts strictly at or before cut_lo (or top_p has not even closed within n_live) and every pruned
        // token sits strictly below min_p_thresh, min_p uniquely determines the exact nucleus {0..b-1}.
        if (use_min_p && b_found && max_pruned_ub < min_p_thresh && (cut_lo < 0 || b <= cut_lo)) {
            if (!(cand_logits[b - 1] > max_pruned_ub)) return false;
            n_keep_out = b;
            return true;
        }

        if (cut_lo <= 0 || cut_hi <= 0 || cut_lo != cut_hi || cut_hi > n_live) return false;
        if (use_min_p && b < cut_hi) return false;
        if (!(cand_logits[cut_hi - 1] > max_pruned_ub)) return false;
        n_keep_out = cut_hi;
        return true;
    }

    // top_p disabled (>= 1.0): only min_p can bound the surviving prefix.
    if (use_min_p && b_found && max_pruned_ub < min_p_thresh && cand_logits[b - 1] > max_pruned_ub) {
        n_keep_out = b;
        return true;
    }
    return false;
}

#undef BASALT_VHEAD_HD

}  // namespace basalt::kernels
