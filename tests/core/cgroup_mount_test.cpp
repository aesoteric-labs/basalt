// tests/core/cgroup_mount_test.cpp - cgroup v2 mountinfo resolution + host_available_memory integration checks.
#include "basalt/core/cgroup_mount.hpp"
#include "basalt/platform/memory.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace {

namespace fs = std::filesystem;

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct TempDir {
    fs::path path;
    TempDir() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("basalt-cgroup-mount-test-" + std::to_string(stamp));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void put(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << text;
}

std::string escape_mountinfo(const fs::path& p) {
    std::string out;
    for (char c : p.generic_string()) {
        if (c == ' ') out += "\\040";
        else if (c == '\t') out += "\\011";
        else if (c == '\\') out += "\\134";
        else out.push_back(c);
    }
    return out;
}

}  // namespace

int main() {
    using basalt::core::CgroupV2Resolved;
    using basalt::core::is_within_cgroup_root;
    using basalt::core::resolve_cgroup_v2_mount;
    using basalt::core::unescape_mountinfo;

    require(unescape_mountinfo("/var/colab\\040dir/a\\011b\\134c") == "/var/colab dir/a\tb\\c",
            "mountinfo octal escapes decoded");
    require(is_within_cgroup_root("/var/colab/cgroup/jupyter-children", "/var/colab/cgroup/jupyter-children"),
            "root equals itself");
    require(is_within_cgroup_root("/var/colab/cgroup/jupyter-children/sub", "/var/colab/cgroup/jupyter-children"),
            "child inside root");
    require(!is_within_cgroup_root("/var/colab/cgroup/jupyter-children2", "/var/colab/cgroup/jupyter-children"),
            "sibling prefix must not match");

    TempDir t;
    const fs::path cg_root = t.path / "sys_cgroup";
    const fs::path colab_mp = t.path / "colab cgroup" / "jupyter-children";
    const fs::path colab_sub = colab_mp / "leaf";
    const fs::path colab_deeper = t.path / "colab_deeper";
    const fs::path mountinfo = t.path / "mountinfo";
    fs::create_directories(cg_root);
    fs::create_directories(colab_sub);
    fs::create_directories(colab_deeper);

    CgroupV2Resolved r;
    require(resolve_cgroup_v2_mount(cg_root, "/box/sub", t.path / "missing_mountinfo", r), "normal path resolves");
    require(r.walk_root == cg_root && r.parts.size() == 2 && r.parts[0] == "box" && r.parts[1] == "sub",
            "normal path parts");

    require(!resolve_cgroup_v2_mount(cg_root, "/../../jupyter-children", t.path / "missing_mountinfo", r),
            "escaping path without mountinfo fails closed");

    put(mountinfo,
        "1069 1068 0:27 / " + escape_mountinfo(cg_root) + " ro - cgroup2 cgroup rw\n"
        "1080 1074 0:27 /../../jupyter-children " + escape_mountinfo(colab_mp) + " ro - cgroup2 cgroup2 rw\n"
        "1090 1074 0:27 /../../jupyter-children/deeper " + escape_mountinfo(colab_deeper) + " ro - cgroup2 cgroup2 rw\n");

    require(resolve_cgroup_v2_mount(cg_root, "/../../jupyter-children", mountinfo, r), "exact Colab match");
    require(r.walk_root == colab_mp && r.path == colab_mp && r.parts.empty(), "exact Colab resolved paths");

    require(resolve_cgroup_v2_mount(cg_root, "/../../jupyter-children/leaf", mountinfo, r), "child Colab match");
    require(r.walk_root == colab_mp && r.path == colab_sub && r.parts.size() == 1 && r.parts[0] == "leaf",
            "child Colab resolved paths");

    require(resolve_cgroup_v2_mount(cg_root, "/../../jupyter-children/deeper", mountinfo, r), "longer mroot match");
    require(r.walk_root == colab_deeper && r.path == colab_deeper, "longest mroot wins");

    require(!resolve_cgroup_v2_mount(cg_root, "/../../jupyter-children2", mountinfo, r), "sibling prefix rejected");
    require(!resolve_cgroup_v2_mount(cg_root, "/../../jupyter-children/leaf/../other", mountinfo, r),
            "dotdot suffix rejected");

    // End-to-end check through basalt::platform::host_available_memory:
    constexpr uint64_t GiB = 1ull << 30;
    const fs::path meminfo_f = t.path / "meminfo";
    const fs::path self_cg_f = t.path / "cgroup";
    put(meminfo_f, "MemTotal: 134217728 kB\nMemAvailable: 104857600 kB\n");   // 100 GiB available
    put(colab_mp / "memory.max", std::to_string(24 * GiB) + "\n");
    put(colab_mp / "memory.current", std::to_string(8 * GiB) + "\n");
    put(colab_mp / "memory.stat",
        "inactive_file " + std::to_string(2 * GiB) + "\nfile_dirty 0\nfile_writeback 0\n");
    put(self_cg_f, "0::/../../jupyter-children\n");

    basalt::platform::HostMemory hm;
    // With mountinfo present beside self_cgroup, resolves the Colab cgroup2 mount limit!
    require(basalt::platform::host_available_memory(hm, meminfo_f.string(), self_cg_f.string(), cg_root.string()),
            "host_available_memory resolved Colab cgroup2 via mountinfo");
    require(hm.cgroup_limit == 24 * GiB && hm.available == 18 * GiB - 24 * GiB / 64,
            "host_available_memory computed exact cgroup2 available bytes");

    // Without mountinfo, escaping path fails closed.
    fs::remove(mountinfo);
    require(!basalt::platform::host_available_memory(hm, meminfo_f.string(), self_cg_f.string(), cg_root.string()),
            "host_available_memory fails closed for escaping cgroup2 path without mountinfo");

    std::puts("cgroup_mount_test: PASS");
    return 0;
}
