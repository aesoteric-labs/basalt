// tests/core/pcie_d2h_fence_test.cpp - CPU unit tests for PCIe RO=1 D2H tail fence detection & param parsing.
#include "basalt/core/pcie_d2h_fence.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        g_fail = 1;
    }
}

std::string write_temp_params(const char* name, const std::string& content) {
    const std::filesystem::path p = std::filesystem::temp_directory_path() / name;
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out << content;
    out.close();
    return p.string();
}

void test_parser_cases() {
    using basalt::core::parse_pcie_relaxed_ordering_params;

    const auto enabled = parse_pcie_relaxed_ordering_params(
        "EnablePCIeGen3: 0\n"
        "EnablePCIERelaxedOrderingMode: 1\n"
        "PreserveVideoMemoryAllocations: 1\n");
    check(enabled.has_value() && *enabled == true, "parser: EnablePCIERelaxedOrderingMode: 1 -> true");

    const auto disabled = parse_pcie_relaxed_ordering_params(
        "EnablePCIeGen3: 1\r\n"
        "  EnablePCIERelaxedOrderingMode : 0  \r\n");
    check(disabled.has_value() && *disabled == false, "parser: EnablePCIERelaxedOrderingMode: 0 with CRLF -> false");

    const auto hex_enabled = parse_pcie_relaxed_ordering_params("EnablePCIERelaxedOrderingMode: 0x1\n");
    check(hex_enabled.has_value() && *hex_enabled == true, "parser: hex 0x1 -> true");

    const auto missing = parse_pcie_relaxed_ordering_params(
        "EnablePCIeGen3: 0\n"
        "EnablePCIERelaxedOrderingModeExtra: 1\n");
    check(!missing.has_value(), "parser: missing key (and prefix-only key) -> nullopt");

    const auto malformed = parse_pcie_relaxed_ordering_params("EnablePCIERelaxedOrderingMode: bogus\n");
    check(malformed.has_value() && *malformed == true, "parser: malformed value -> fail-safe true");

    const auto empty_val = parse_pcie_relaxed_ordering_params("EnablePCIERelaxedOrderingMode:\n");
    check(empty_val.has_value() && *empty_val == true, "parser: empty value -> fail-safe true");
}

void test_detect_and_env_override() {
    using basalt::core::detect_pcie_d2h_fence;
    using basalt::core::parse_pcie_d2h_fence_env;

    check(parse_pcie_d2h_fence_env("0") == std::optional<bool>{false}, "env: 0 -> false");
    check(parse_pcie_d2h_fence_env("1") == std::optional<bool>{true}, "env: 1 -> true");
    check(parse_pcie_d2h_fence_env("false") == std::optional<bool>{false}, "env: false -> false");
    check(parse_pcie_d2h_fence_env("TRUE") == std::optional<bool>{true}, "env: TRUE -> true");
    check(!parse_pcie_d2h_fence_env(nullptr).has_value(), "env: null -> nullopt");
    check(!parse_pcie_d2h_fence_env("").has_value(), "env: empty -> nullopt");
    check(!parse_pcie_d2h_fence_env("maybe").has_value(), "env: unknown -> nullopt");

    const std::string p_on = write_temp_params("basalt_pcie_ro_on.params",
                                               "EnablePCIeGen3: 0\nEnablePCIERelaxedOrderingMode: 1\n");
    const std::string p_off = write_temp_params("basalt_pcie_ro_off.params",
                                                "EnablePCIeGen3: 0\nEnablePCIERelaxedOrderingMode: 0\n");
    const std::string p_missing = write_temp_params("basalt_pcie_ro_missing.params",
                                                    "EnablePCIeGen3: 0\nPreserveVideoMemoryAllocations: 1\n");
    const std::string p_unreadable =
        (std::filesystem::temp_directory_path() / "basalt_pcie_ro_does_not_exist_9f8e7d.params").string();
    std::error_code ec;
    std::filesystem::remove(p_unreadable, ec);

    // Linux detection from file
    check(detect_pcie_d2h_fence(p_on.c_str(), nullptr, /*is_linux=*/true) == true, "detect Linux RO=1 -> true");
    check(detect_pcie_d2h_fence(p_off.c_str(), nullptr, /*is_linux=*/true) == false, "detect Linux RO=0 -> false");
    check(detect_pcie_d2h_fence(p_missing.c_str(), nullptr, /*is_linux=*/true) == false,
          "detect Linux missing key -> false");
    check(detect_pcie_d2h_fence(p_unreadable.c_str(), nullptr, /*is_linux=*/true) == true,
          "detect Linux unreadable path -> fail-safe true");
    check(detect_pcie_d2h_fence(nullptr, nullptr, /*is_linux=*/true) == true,
          "detect Linux null path -> fail-safe true");

    // Non-Linux defaults to false
    check(detect_pcie_d2h_fence(p_on.c_str(), nullptr, /*is_linux=*/false) == false,
          "detect non-Linux RO=1 file -> false");
    check(detect_pcie_d2h_fence(p_unreadable.c_str(), nullptr, /*is_linux=*/false) == false,
          "detect non-Linux unreadable path -> false");

    // Env override takes precedence over file and platform
    check(detect_pcie_d2h_fence(p_on.c_str(), "0", /*is_linux=*/true) == false, "env=0 overrides RO=1");
    check(detect_pcie_d2h_fence(p_unreadable.c_str(), "0", /*is_linux=*/true) == false, "env=0 overrides unreadable");
    check(detect_pcie_d2h_fence(p_off.c_str(), "1", /*is_linux=*/true) == true, "env=1 overrides RO=0");
    check(detect_pcie_d2h_fence(p_missing.c_str(), "1", /*is_linux=*/true) == true, "env=1 overrides missing key");
    check(detect_pcie_d2h_fence(p_off.c_str(), "1", /*is_linux=*/false) == true, "env=1 overrides non-Linux");
    // Unrecognized env falls through to file
    check(detect_pcie_d2h_fence(p_off.c_str(), "bogus", /*is_linux=*/true) == false,
          "unrecognized env falls through to RO=0");
    check(detect_pcie_d2h_fence(p_on.c_str(), "bogus", /*is_linux=*/true) == true,
          "unrecognized env falls through to RO=1");

    // Safe no-ops on null/zero inputs and idempotent cached query (CPU-safe with no GPU required)
    check(basalt::core::pcie_d2h_fence_enabled() == basalt::core::pcie_d2h_fence_enabled(),
          "pcie_d2h_fence_enabled() is idempotent");
    check(basalt::core::flush_d2h_tail(nullptr, 64, nullptr) == cudaSuccess, "flush_d2h_tail(nullptr, 64) -> cudaSuccess");
    const uint64_t word = 0;
    check(basalt::core::flush_d2h_tail(&word, 0, nullptr) == cudaSuccess, "flush_d2h_tail(&word, 0) -> cudaSuccess");
    check(basalt::core::flush_d2h_tails_batch(nullptr, 0, nullptr) == cudaSuccess,
          "flush_d2h_tails_batch(nullptr, 0) -> cudaSuccess");
    const basalt::core::D2hFenceSpan empty_spans[] = {{nullptr, 64}, {&word, 0}};
    check(basalt::core::flush_d2h_tails_batch(empty_spans, 2, nullptr) == cudaSuccess,
          "flush_d2h_tails_batch(all empty spans) -> cudaSuccess");

    std::filesystem::remove(p_on, ec);
    std::filesystem::remove(p_off, ec);
    std::filesystem::remove(p_missing, ec);
}

}  // namespace

int main() {
    test_parser_cases();
    test_detect_and_env_override();
    std::printf("pcie_d2h_fence_test: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail;
}
