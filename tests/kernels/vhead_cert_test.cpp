// tests/kernels/vhead_cert_test.cpp - CPU unit tests for `vhead_cert.hpp`: FTZ underflow-floor scaling
// counterexample, minimum rescored sample-size guard, and top-p / min-p certificate invariants.
#include "basalt/kernels/vhead_cert.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

namespace bk = basalt::kernels;

namespace {

int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

}  // namespace

int main() {
    // 1. Adversarial FP32 FTZ underflow counterexample:
    //    m_ref - m_cand = +84 (e.g. a false-positive proxy outlier pushed m_ref 84 units above the true max m_cand).
    //    Pruned rows at x = m_cand - 5 have x - m_ref = -89 < -87.34, so FP32 __expf(x - m_ref) flushes to 0.0f
    //    and c.z_pruned == 0.0, even though their true mass in the m_cand frame is 127280 * exp(-5) = ~857.6!
    //    Wrapping the FTZ floor inside `(... + n_pruned * 2e-38) * scale` scales 127280 * 2e-38 * exp(84) ~= 7.7e3,
    //    so vhead_topp_certify MUST reject and force exact fallback rather than falsely certifying.
    {
        bk::VheadColCert c{};
        c.thr = -4.5f;
        c.m_ref = 84.0f;
        c.max_pruned_proxy = -5.0f;
        c.max_pos_err = 0.0f;
        c.z_rescored = std::exp(-84.0);   // corresponds to z_cand = 1.0 in m_cand = 0.0 frame
        c.z_pruned = 0.0;                 // all pruned __expf(x - m_ref) flushed to 0 under FTZ
        c.sum_err = 0.0;
        c.sum_sq_err = 0.0;
        c.n_pruned = 127280u;
        c.n_rescored = 2000u;
        c.overflow = 0u;

        std::vector<float> tx(bk::kVheadTopPCandMax, -INFINITY);
        std::vector<double> te(bk::kVheadTopPCandMax, 0.0);
        tx[0] = 0.0f;
        te[0] = 1.0;

        double z_cand = 0.0, z_tail_ub = 0.0;
        float max_pruned_ub = 0.0f;
        const bool ok_b = bk::vhead_cert_bounds(c, tx[0], z_cand, max_pruned_ub, z_tail_ub);
        CHECK(ok_b);
        CHECK(z_tail_ub > 100.0);   // huge tail uncertainty from scaled FTZ floor -> cannot certify
        int n_keep = 0;
        CHECK(!bk::vhead_topp_certify(tx.data(), te.data(), bk::kVheadTopPCandMax, z_cand, z_tail_ub, max_pruned_ub,
                                      0.95f, 0.0f, 1, n_keep));
    }

    // 2. Minimum rescored sample-size guard (`n_pruned > 0 && n_rescored < 32` must reject):
    //    Empirical residual moments (mean_err, rms_err, max_pos_err) need >= 32 rescored samples when rows were pruned.
    {
        bk::VheadColCert c{};
        c.thr = 0.0f;
        c.m_ref = 20.0f;
        c.max_pruned_proxy = -1.0f;
        c.max_pos_err = 0.5f;
        c.z_rescored = 1.0;
        c.z_pruned = 1e-6;
        c.sum_err = 0.0;
        c.sum_sq_err = 4.0;
        c.n_pruned = 1000u;
        c.overflow = 0u;

        double z_cand = 0.0, z_tail_ub = 0.0;
        float max_pruned_ub = 0.0f;

        c.n_rescored = 1u;
        CHECK(!bk::vhead_cert_bounds(c, 20.0f, z_cand, max_pruned_ub, z_tail_ub));
        c.n_rescored = 31u;
        CHECK(!bk::vhead_cert_bounds(c, 20.0f, z_cand, max_pruned_ub, z_tail_ub));

        // Exact boundary n_rescored == 32 is accepted
        c.n_rescored = 32u;
        CHECK(bk::vhead_cert_bounds(c, 20.0f, z_cand, max_pruned_ub, z_tail_ub));

        // When n_pruned == 0, every vocabulary row was rescored exactly so n_rescored < 32 is still exact
        c.n_pruned = 0u;
        c.n_rescored = 3u;
        CHECK(bk::vhead_cert_bounds(c, 20.0f, z_cand, max_pruned_ub, z_tail_ub));
        CHECK(z_tail_ub == 0.0 && max_pruned_ub == -INFINITY);
    }

    // 3. Overflow / non-finite / shift-range guards
    {
        bk::VheadColCert c{};
        c.m_ref = 10.0f;
        c.max_pruned_proxy = 0.0f;
        c.z_rescored = 1.0;
        c.n_rescored = 64u;
        c.n_pruned = 100u;

        double z_cand = 0.0, z_tail_ub = 0.0;
        float max_pruned_ub = 0.0f;

        bk::VheadColCert bad = c;
        bad.overflow = 1u;
        CHECK(!bk::vhead_cert_bounds(bad, 10.0f, z_cand, max_pruned_ub, z_tail_ub));

        bad = c;
        bad.m_ref = 600.0f;   // |m_ref - m_cand| > 500 -> reject
        CHECK(!bk::vhead_cert_bounds(bad, 10.0f, z_cand, max_pruned_ub, z_tail_ub));

        bad = c;
        bad.max_pruned_proxy = NAN;
        CHECK(!bk::vhead_cert_bounds(bad, 10.0f, z_cand, max_pruned_ub, z_tail_ub));

        bad = c;
        bad.z_pruned = -1.0;
        CHECK(!bk::vhead_cert_bounds(bad, 10.0f, z_cand, max_pruned_ub, z_tail_ub));
    }

    if (g_fail) return 1;
    std::printf("vhead_cert_test: ok\n");
    return 0;
}
