// src/kernels/cpu/pool_schedule.cpp - pure CPU expert pool sizing, L3-group partitioning, round-robin CCD core order,
// and Longest-Processing-Time-first (LPT) job sorting helpers.
#include "basalt/kernels/cpu/pool.hpp"

#include "basalt/kernels/cpu/cpu_quota.hpp"

#include <algorithm>
#include <map>
#include <unordered_set>

namespace basalt::kernels::cpu {

std::vector<int> physical_cores(bool skip_first, PoolAffinity affinity) {
    return detect_cpu_topology(skip_first, affinity).worker_cores;
}

int auto_pool_workers(int worker_cores, int p_cores, int e_cores, bool hybrid, double cpu_quota, PoolAffinity affinity) {
    int n = worker_cores;
    if (hybrid && affinity != PoolAffinity::All) {
        n = (std::max)(1, p_cores - 1);
        if (affinity == PoolAffinity::Auto) n = (std::min)(n + e_cores, worker_cores);
    }
    if (cpu_quota > 0) {
        const int fit = (std::max)(1, (int) cpu_quota - 1);
        if (fit < n) n = fit;
    }
    return (std::max)(1, n);
}

int auto_pool_low_workers(int worker_cores, int p_cores, int e_cores, bool hybrid, double cpu_quota) {
    const int low = auto_pool_workers(worker_cores, p_cores, e_cores / 2, hybrid, cpu_quota, PoolAffinity::Auto);
    return low < auto_pool_workers(worker_cores, p_cores, e_cores, hybrid, cpu_quota, PoolAffinity::Auto) ? low : 0;
}

PoolCount start_pool_workers(int given, bool affinity_given, PoolAffinity affinity) {
    if (given > 0) return {given};
    const CpuTopology topo = detect_cpu_topology(true);
    const PoolAffinity pick = !affinity_given || affinity == PoolAffinity::Auto ? PoolAffinity::Auto
                              : affinity == PoolAffinity::PCores               ? PoolAffinity::PCores
                                                                               : PoolAffinity::All;
    const int cores = (int) topo.worker_cores.size();
    const double quota = cgroup_cpu_quota();
    const int n = auto_pool_workers(cores, topo.p_cores, topo.e_cores, topo.is_hybrid, quota, pick);
    if (affinity_given) return {n};
    return {n, auto_pool_low_workers(cores, topo.p_cores, topo.e_cores, topo.is_hybrid, quota)};
}

std::vector<std::vector<int>> normalize_l3_groups(const std::vector<std::vector<int>>& raw_groups,
                                                  const std::vector<int>& allowed_cores, int max_groups) {
    if (raw_groups.empty() || max_groups < 1) return {};

    std::unordered_set<int> allowed_set;
    if (!allowed_cores.empty()) {
        allowed_set.reserve(allowed_cores.size());
        for (int c : allowed_cores) {
            if (c >= 0) allowed_set.insert(c);
        }
    }

    std::unordered_set<int> seen;
    std::vector<std::vector<int>> filtered;
    filtered.reserve(raw_groups.size());
    for (const std::vector<int>& g : raw_groups) {
        std::vector<int> out;
        out.reserve(g.size());
        for (int c : g) {
            if (c < 0) continue;
            if (!allowed_set.empty() && allowed_set.find(c) == allowed_set.end()) continue;
            if (seen.insert(c).second) out.push_back(c);
        }
        if (!out.empty()) {
            std::sort(out.begin(), out.end());
            filtered.push_back(std::move(out));
        }
    }

    if ((int) filtered.size() <= max_groups) return filtered;

    // Partition by 64-CPU processor group (`cpu / 64`) so adjacent merges never span Windows processor groups.
    std::map<int, std::vector<std::vector<int>>> by_pg;
    for (auto& g : filtered) by_pg[g.front() / 64].push_back(std::move(g));

    std::vector<std::pair<int, std::vector<std::vector<int>>>> buckets;
    buckets.reserve(by_pg.size());
    for (auto& kv : by_pg) buckets.emplace_back(kv.first, std::move(kv.second));
    if ((int) buckets.size() > max_groups) {
        std::stable_sort(buckets.begin(), buckets.end(), [](const auto& a, const auto& b) {
            size_t ca = 0, cb = 0;
            for (const auto& g : a.second) ca += g.size();
            for (const auto& g : b.second) cb += g.size();
            return ca > cb;
        });
        buckets.resize((size_t) max_groups);
        std::sort(buckets.begin(), buckets.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    }

    // Allocate `max_groups` slots across buckets (at least 1 each), preferring buckets with more raw groups.
    std::vector<int> alloc(buckets.size(), 1);
    int rem = max_groups - (int) buckets.size();
    while (rem > 0) {
        size_t best = buckets.size();
        for (size_t i = 0; i < buckets.size(); ++i) {
            if (alloc[i] >= (int) buckets[i].second.size()) continue;
            if (best == buckets.size() ||
                (int) buckets[i].second.size() * alloc[best] > (int) buckets[best].second.size() * alloc[i])
                best = i;
        }
        if (best == buckets.size()) break;
        ++alloc[best];
        --rem;
    }

    std::vector<std::vector<int>> merged;
    merged.reserve((size_t) max_groups);
    for (size_t b = 0; b < buckets.size(); ++b) {
        const auto& src_list = buckets[b].second;
        const int target = (std::min)(alloc[b], (int) src_list.size());
        const size_t total = src_list.size();
        for (int dst = 0; dst < target; ++dst) {
            std::vector<int> m;
            const size_t lo = total * (size_t) dst / (size_t) target;
            const size_t hi = total * (size_t) (dst + 1) / (size_t) target;
            for (size_t src = lo; src < hi; ++src)
                m.insert(m.end(), src_list[src].begin(), src_list[src].end());
            std::sort(m.begin(), m.end());
            merged.push_back(std::move(m));
        }
    }
    return merged;
}

std::vector<int> round_robin_group_assignment(const std::vector<std::vector<int>>& groups, int n_workers) {
    std::vector<int> out;
    if (groups.empty() || n_workers <= 0) return out;
    out.reserve((size_t) n_workers);
    const int G = (int) groups.size();
    size_t max_len = 0;
    for (const auto& g : groups) max_len = (std::max)(max_len, g.size());
    if (max_len == 0) return out;
    // Fill one core per group per round-robin wave so smaller groups are never oversubscribed while larger groups
    // still have unclaimed physical cores; if n_workers exceeds total cores, wrap cleanly round-robin.
    for (size_t col = 0; col < max_len && (int) out.size() < n_workers; ++col) {
        for (int g = 0; g < G && (int) out.size() < n_workers; ++g) {
            if (col < groups[(size_t) g].size()) out.push_back(g);
        }
    }
    for (int i = 0; (int) out.size() < n_workers; ++i) out.push_back(out[(size_t) (i % (int) out.size())]);
    return out;
}

void sort_jobs_lpt(ExpertJobMulti* jobs, int n) {
    if (jobs == nullptr || n <= 1) return;
    bool sorted = true;
    for (int i = 1; i < n; ++i) {
        if (jobs[i].nt > jobs[i - 1].nt) {
            sorted = false;
            break;
        }
    }
    if (sorted) return;
    std::stable_sort(jobs, jobs + n, [](const ExpertJobMulti& a, const ExpertJobMulti& b) { return a.nt > b.nt; });
}

void group_rows_gran(int g, int groups, int rows, int gran, int& lo, int& hi) {
    if (gran <= 1 || rows % gran != 0) {
        ExpertPool::group_rows(g, groups, rows, lo, hi);
        return;
    }
    const int nblk = rows / gran;
    lo = (int) ((int64_t) nblk * g / groups) * gran;
    hi = (int) ((int64_t) nblk * (g + 1) / groups) * gran;
}

}  // namespace basalt::kernels::cpu
