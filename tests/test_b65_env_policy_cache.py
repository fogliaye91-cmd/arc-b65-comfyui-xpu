"""Unit and microbenchmark tests for cached B65 environment policy helpers.

Validates patches/omni_xpu_kernel/0001-b65-device-and-torch215-216.patch:
1. Unified diff hunk line counts and clean `patch -p1` application (zero fuzz/offset).
2. Presence of the "OMNI_XPU_NA3D_SKU" literal checked by scripts/check_stack.py.
3. Functional unit tests for `local_b65_mapping` and `na3d_sku_allowed` extracted
   verbatim from the patch and compiled with both C++17 and C++20.
4. Before-and-after microbenchmark over 2,000,000 iterations with 33 and 83
   environment entries confirming constant-time cached lookup.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PATCH_FILE = REPO_ROOT / "patches" / "omni_xpu_kernel" / "0001-b65-device-and-torch215-216.patch"

HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

# Device IDs matching omni_xpu_kernel/csrc/bmg_device_policy.h & device_utils.h
DEV_BMG_E210 = 0xE210
DEV_ARC_B580 = 0xE20B
DEV_ARC_PRO_B60 = 0xE211
DEV_ARC_PRO_B50 = 0xE212
DEV_ARC_PRO_B65 = 0xE222
DEV_ARC_PRO_B70 = 0xE223


@dataclass
class Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: list[str]


def parse_unified_diff(patch_text: str) -> dict[str, list[Hunk]]:
    """Parse a unified diff into {relative_path: [Hunk, ...]}."""
    files: dict[str, list[Hunk]] = {}
    current_file: str | None = None
    current_hunk: Hunk | None = None

    for line in patch_text.splitlines():
        if line.startswith("--- a/"):
            current_hunk = None
            continue
        if line.startswith("+++ b/"):
            current_file = line[len("+++ b/") :]
            files[current_file] = []
            current_hunk = None
            continue
        match = HUNK_HEADER_RE.match(line)
        if match:
            assert current_file is not None, f"Hunk without file header: {line}"
            old_start = int(match.group(1))
            old_count = int(match.group(2)) if match.group(2) is not None else 1
            new_start = int(match.group(3))
            new_count = int(match.group(4)) if match.group(4) is not None else 1
            current_hunk = Hunk(old_start, old_count, new_start, new_count, [])
            files[current_file].append(current_hunk)
            continue
        if current_hunk is not None and line and line[0] in (" ", "+", "-"):
            current_hunk.lines.append(line)
    return files


def reconstruct_upstream_file(hunks: list[Hunk]) -> str:
    """Build a synthetic upstream file whose lines match every hunk's context."""
    max_line = max(h.old_start + h.old_count for h in hunks) + 5
    lines = [f"// filler line {i}" for i in range(1, max_line + 1)]
    for hunk in hunks:
        idx = hunk.old_start - 1
        for raw in hunk.lines:
            if raw[0] in (" ", "-"):
                lines[idx] = raw[1:]
                idx += 1
    return "\n".join(lines) + "\n"


def extract_added_function(hunks: list[Hunk], signature_prefix: str) -> str:
    """Extract a function definition added by a patch hunk."""
    added_lines = [line[1:] for h in hunks for line in h.lines if line.startswith("+")]
    start = None
    for idx, line in enumerate(added_lines):
        if line.startswith(signature_prefix):
            start = idx
            break
    assert start is not None, f"Could not find {signature_prefix!r} in patch"

    brace_depth = 0
    seen_open = False
    collected: list[str] = []
    for line in added_lines[start:]:
        collected.append(line)
        brace_depth += line.count("{") - line.count("}")
        if "{" in line:
            seen_open = True
        if seen_open and brace_depth == 0:
            break
    assert seen_open and brace_depth == 0, f"Unbalanced braces extracting {signature_prefix!r}"
    return "\n".join(collected)


def find_cxx_compiler() -> str:
    for candidate in ("g++", "clang++", "c++"):
        path = shutil.which(candidate)
        if path:
            return path
    pytest.skip("No C++ compiler (g++/clang++) available")


HARNESS_TEMPLATE = r"""
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <string_view>

enum class BmgSku {
    unknown,
    b60,
    b70,
    b580,
    b50,
};

constexpr uint32_t kArcProB60 = 0xE211;
constexpr uint32_t kArcProB50 = 0xE212;
constexpr uint32_t kArcProB70 = 0xE223;
constexpr uint32_t kArcProB65 = 0xE222;

namespace omni_xpu::device {
constexpr uint32_t kBmgE210 = 0xE210;
constexpr uint32_t kArcB580 = 0xE20B;
constexpr uint32_t kArcProB60 = 0xE211;
constexpr uint32_t kArcProB50 = 0xE212;
constexpr uint32_t kArcProB65 = 0xE222;
constexpr uint32_t kArcProB70 = 0xE223;
}  // namespace omni_xpu::device

// --- Patched helpers extracted verbatim from 0001-b65-device-and-torch215-216.patch ---
__LOCAL_B65_MAPPING__

__NA3D_SKU_ALLOWED__
// --- End patched helpers ---

// Baseline uncached implementations prior to this optimization (for microbenchmarking).
inline BmgSku uncached_local_b65_mapping(uint32_t device_id) {
    if (device_id != kArcProB65) {
        return BmgSku::unknown;
    }
    const char* value = std::getenv("OMNI_XPU_B65_AS");
    if (value == nullptr || value[0] == '\0') {
        return BmgSku::unknown;
    }
    const std::string mapping(value);
    if (mapping == "b60") {
        return BmgSku::b60;
    }
    if (mapping == "b70") {
        return BmgSku::b70;
    }
    if (mapping == "b580") {
        return BmgSku::b580;
    }
    if (mapping == "b50") {
        return BmgSku::b50;
    }
    return BmgSku::unknown;
}

inline bool uncached_na3d_sku_allowed(uint32_t device_id) {
    if (device_id == omni_xpu::device::kArcProB70) {
        return true;
    }
    const char* value = std::getenv("OMNI_XPU_NA3D_SKU");
    if (value == nullptr || value[0] == '\0') {
        return false;
    }
    const char* sku = nullptr;
    switch (device_id) {
        case omni_xpu::device::kBmgE210:
        case omni_xpu::device::kArcProB60:
            sku = "b60";
            break;
        case omni_xpu::device::kArcB580:
            sku = "b580";
            break;
        case omni_xpu::device::kArcProB50:
            sku = "b50";
            break;
        default:
            break;
    }
    const std::string tokens(value);
    size_t pos = 0;
    while (pos <= tokens.size()) {
        const size_t comma = tokens.find(',', pos);
        std::string token = tokens.substr(
            pos, comma == std::string::npos ? std::string::npos : comma - pos);
        const size_t first = token.find_first_not_of(" \t");
        if (first == std::string::npos) {
            token.clear();
        } else {
            token = token.substr(first, token.find_last_not_of(" \t") - first + 1);
        }
        if (token == "all" || token == "bmg") {
            return true;
        }
        if (sku != nullptr && token == sku) {
            return true;
        }
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1;
    }
    return false;
}

static const char* sku_name(BmgSku sku) {
    switch (sku) {
        case BmgSku::b60: return "b60";
        case BmgSku::b70: return "b70";
        case BmgSku::b580: return "b580";
        case BmgSku::b50: return "b50";
        case BmgSku::unknown: return "unknown";
    }
    return "unknown";
}

__attribute__((noinline)) static int call_cached_b65(uint32_t dev) {
    return static_cast<int>(local_b65_mapping(dev));
}

__attribute__((noinline)) static int call_uncached_b65(uint32_t dev) {
    return static_cast<int>(uncached_local_b65_mapping(dev));
}

__attribute__((noinline)) static int call_cached_na3d(uint32_t dev) {
    return na3d_sku_allowed(dev) ? 1 : 0;
}

__attribute__((noinline)) static int call_uncached_na3d(uint32_t dev) {
    return uncached_na3d_sku_allowed(dev) ? 1 : 0;
}

template <typename Fn>
static double bench_ns(Fn fn, uint32_t dev, int iterations) {
    // Warm up static initialization once before timing.
    volatile int warmup = fn(dev);
    (void)warmup;
    int acc = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) {
        acc += fn(dev);
        asm volatile("" : "+r"(acc));
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (acc < 0) {
        std::cerr << "impossible\n";
    }
    const double total_ns =
        std::chrono::duration<double, std::nano>(t1 - t0).count();
    return total_ns / static_cast<double>(iterations);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        return 2;
    }
    const std::string_view mode(argv[1]);

    if (mode == "b65") {
        std::cout << "{";
        for (int i = 2; i < argc; ++i) {
            const uint32_t dev = static_cast<uint32_t>(std::stoul(argv[i], nullptr, 0));
            if (i > 2) std::cout << ",";
            std::cout << "\"" << argv[i] << "\":\"" << sku_name(local_b65_mapping(dev)) << "\"";
        }
        std::cout << "}\n";
        return 0;
    }

    if (mode == "na3d") {
        std::cout << "{";
        for (int i = 2; i < argc; ++i) {
            const uint32_t dev = static_cast<uint32_t>(std::stoul(argv[i], nullptr, 0));
            if (i > 2) std::cout << ",";
            std::cout << "\"" << argv[i] << "\":" << (na3d_sku_allowed(dev) ? "true" : "false");
        }
        std::cout << "}\n";
        return 0;
    }

    if (mode == "b65_cache_mutation") {
        const char* first = sku_name(local_b65_mapping(kArcProB65));
        setenv("OMNI_XPU_B65_AS", "b50", 1);
        const char* after_set = sku_name(local_b65_mapping(kArcProB65));
        unsetenv("OMNI_XPU_B65_AS");
        const char* after_unset = sku_name(local_b65_mapping(kArcProB65));
        std::cout << "{\"first\":\"" << first
                  << "\",\"after_set\":\"" << after_set
                  << "\",\"after_unset\":\"" << after_unset << "\"}\n";
        return 0;
    }

    if (mode == "b65_early_guard") {
        const char* non_b65 = sku_name(local_b65_mapping(kArcProB70));
        setenv("OMNI_XPU_B65_AS", "b70", 1);
        const char* b65_after = sku_name(local_b65_mapping(kArcProB65));
        std::cout << "{\"non_b65\":\"" << non_b65
                  << "\",\"b65_after\":\"" << b65_after << "\"}\n";
        return 0;
    }

    if (mode == "na3d_cache_mutation") {
        const bool first_b65 = na3d_sku_allowed(omni_xpu::device::kArcProB65);
        const bool first_b60 = na3d_sku_allowed(omni_xpu::device::kArcProB60);
        setenv("OMNI_XPU_NA3D_SKU", "all", 1);
        const bool after_set_b65 = na3d_sku_allowed(omni_xpu::device::kArcProB65);
        unsetenv("OMNI_XPU_NA3D_SKU");
        const bool after_unset_b60 = na3d_sku_allowed(omni_xpu::device::kArcProB60);
        std::cout << "{\"first_b65\":" << (first_b65 ? "true" : "false")
                  << ",\"first_b60\":" << (first_b60 ? "true" : "false")
                  << ",\"after_set_b65\":" << (after_set_b65 ? "true" : "false")
                  << ",\"after_unset_b60\":" << (after_unset_b60 ? "true" : "false")
                  << "}\n";
        return 0;
    }

    if (mode == "na3d_early_guard") {
        const bool b70_first = na3d_sku_allowed(omni_xpu::device::kArcProB70);
        setenv("OMNI_XPU_NA3D_SKU", "bmg", 1);
        const bool b65_after = na3d_sku_allowed(omni_xpu::device::kArcProB65);
        std::cout << "{\"b70_first\":" << (b70_first ? "true" : "false")
                  << ",\"b65_after\":" << (b65_after ? "true" : "false") << "}\n";
        return 0;
    }

    if (mode == "bench") {
        const int iters = argc >= 3 ? std::stoi(argv[2]) : 2000000;
        const double uncached_b65 = bench_ns(call_uncached_b65, kArcProB65, iters);
        const double cached_b65 = bench_ns(call_cached_b65, kArcProB65, iters);
        const double uncached_na3d = bench_ns(call_uncached_na3d, omni_xpu::device::kArcProB65, iters);
        const double cached_na3d = bench_ns(call_cached_na3d, omni_xpu::device::kArcProB65, iters);
        std::cout << "{\"iterations\":" << iters
                  << ",\"uncached_b65_ns\":" << uncached_b65
                  << ",\"cached_b65_ns\":" << cached_b65
                  << ",\"uncached_na3d_ns\":" << uncached_na3d
                  << ",\"cached_na3d_ns\":" << cached_na3d
                  << "}\n";
        return 0;
    }

    return 3;
}
"""


@pytest.fixture(scope="module")
def compiled_harness(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cxx = find_cxx_compiler()
    patch_text = PATCH_FILE.read_text(encoding="utf-8")
    files = parse_unified_diff(patch_text)

    local_b65_fn = extract_added_function(
        files["omni_xpu_kernel/csrc/bmg_device_policy.h"],
        "inline BmgSku local_b65_mapping(",
    )
    na3d_fn = extract_added_function(
        files["omni_xpu_kernel/csrc/kitchen_na3d.cpp"],
        "inline bool na3d_sku_allowed(",
    )

    src = (
        HARNESS_TEMPLATE.replace("__LOCAL_B65_MAPPING__", local_b65_fn)
        .replace("__NA3D_SKU_ALLOWED__", na3d_fn)
    )

    build_dir = tmp_path_factory.mktemp("b65_env_policy_harness")
    src_path = build_dir / "harness.cpp"
    src_path.write_text(src, encoding="utf-8")

    # Verify the patched helpers compile cleanly under both C++17 and C++20.
    bin_cpp17 = build_dir / "harness_cpp17"
    subprocess.run(
        [cxx, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", str(src_path), "-o", str(bin_cpp17)],
        check=True,
    )

    bin_cpp20 = build_dir / "harness_cpp20"
    subprocess.run(
        [cxx, "-O2", "-std=c++20", "-Wall", "-Wextra", "-Werror", str(src_path), "-o", str(bin_cpp20)],
        check=True,
    )
    return bin_cpp20


def run_harness(binary: Path, args: list[str], env: dict[str, str]) -> dict:
    proc = subprocess.run(
        [str(binary), *args],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_patch_hunk_headers_and_clean_apply(tmp_path: Path) -> None:
    """Verify hunk line counts, zero-fuzz `patch -p1`, and check_stack.py marker."""
    patch_text = PATCH_FILE.read_text(encoding="utf-8")
    files = parse_unified_diff(patch_text)
    assert "omni_xpu_kernel/csrc/bmg_device_policy.h" in files
    assert "omni_xpu_kernel/csrc/kitchen_na3d.cpp" in files

    for rel_path, hunks in files.items():
        delta = 0
        for hunk in hunks:
            actual_old = sum(1 for line in hunk.lines if line[0] in (" ", "-"))
            actual_new = sum(1 for line in hunk.lines if line[0] in (" ", "+"))
            assert actual_old == hunk.old_count, (
                f"{rel_path}: hunk at -{hunk.old_start} declares old_count={hunk.old_count} "
                f"but has {actual_old} lines"
            )
            assert actual_new == hunk.new_count, (
                f"{rel_path}: hunk at +{hunk.new_start} declares new_count={hunk.new_count} "
                f"but has {actual_new} lines"
            )
            assert hunk.new_start == hunk.old_start + delta, (
                f"{rel_path}: hunk +{hunk.new_start} expected +{hunk.old_start + delta}"
            )
            delta += actual_new - actual_old

        target = tmp_path / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(reconstruct_upstream_file(hunks), encoding="utf-8")

    patch_bin = shutil.which("patch")
    assert patch_bin is not None, "patch binary not found"
    res = subprocess.run(
        [patch_bin, "-d", str(tmp_path), "-p1", "--fuzz=0", "--no-backup-if-mismatch"],
        input=patch_text,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "offset" not in res.stdout.lower(), f"Unexpected patch offset:\n{res.stdout}"
    assert "fuzz" not in res.stdout.lower(), f"Unexpected patch fuzz:\n{res.stdout}"

    # Verify scripts/check_stack.py marker remains intact in patched kitchen_na3d.cpp.
    patched_na3d = (tmp_path / "omni_xpu_kernel/csrc/kitchen_na3d.cpp").read_text(encoding="utf-8")
    assert "OMNI_XPU_NA3D_SKU" in patched_na3d


@pytest.mark.parametrize(
    ("env_val", "expected_b65"),
    [
        (None, "unknown"),
        ("", "unknown"),
        ("b60", "b60"),
        ("b70", "b70"),
        ("b580", "b580"),
        ("b50", "b50"),
        ("generic", "unknown"),
        ("generic-bmg", "unknown"),
        ("B70", "unknown"),
        (" b70 ", "unknown"),
        ("unknown-sku", "unknown"),
    ],
)
def test_local_b65_mapping_values_and_non_b65_devices(
    compiled_harness: Path, env_val: str | None, expected_b65: str
) -> None:
    env: dict[str, str] = {}
    if env_val is not None:
        env["OMNI_XPU_B65_AS"] = env_val

    devices = [
        hex(DEV_ARC_PRO_B65),
        hex(DEV_ARC_PRO_B70),
        hex(DEV_ARC_PRO_B60),
        hex(DEV_ARC_PRO_B50),
        hex(DEV_BMG_E210),
        hex(DEV_ARC_B580),
    ]
    out = run_harness(compiled_harness, ["b65", *devices], env)
    assert out[hex(DEV_ARC_PRO_B65)] == expected_b65
    for other in devices[1:]:
        assert out[other] == "unknown"


def test_local_b65_mapping_caching_and_early_guard(compiled_harness: Path) -> None:
    # Once initialized on B65, subsequent env mutations do not alter the cached SKU.
    mut = run_harness(compiled_harness, ["b65_cache_mutation"], {"OMNI_XPU_B65_AS": "b70"})
    assert mut == {"first": "b70", "after_set": "b70", "after_unset": "b70"}

    # Calling with a non-B65 device returns early without initializing the B65 static.
    guard = run_harness(compiled_harness, ["b65_early_guard"], {})
    assert guard == {"non_b65": "unknown", "b65_after": "b70"}


@pytest.mark.parametrize(
    ("env_val", "expected"),
    [
        (
            None,
            {
                DEV_ARC_PRO_B70: True,
                DEV_ARC_PRO_B65: False,
                DEV_ARC_PRO_B60: False,
                DEV_ARC_PRO_B50: False,
                DEV_BMG_E210: False,
                DEV_ARC_B580: False,
            },
        ),
        (
            "",
            {
                DEV_ARC_PRO_B70: True,
                DEV_ARC_PRO_B65: False,
                DEV_ARC_PRO_B60: False,
                DEV_ARC_PRO_B50: False,
                DEV_BMG_E210: False,
                DEV_ARC_B580: False,
            },
        ),
        (
            "  \t , \t , ",
            {
                DEV_ARC_PRO_B70: True,
                DEV_ARC_PRO_B65: False,
                DEV_ARC_PRO_B60: False,
                DEV_ARC_PRO_B50: False,
                DEV_BMG_E210: False,
                DEV_ARC_B580: False,
            },
        ),
        (
            "all",
            {
                DEV_ARC_PRO_B70: True,
                DEV_ARC_PRO_B65: True,
                DEV_ARC_PRO_B60: True,
                DEV_ARC_PRO_B50: True,
                DEV_BMG_E210: True,
                DEV_ARC_B580: True,
            },
        ),
        (
            "bmg",
            {
                DEV_ARC_PRO_B70: True,
                DEV_ARC_PRO_B65: True,
                DEV_ARC_PRO_B60: True,
                DEV_ARC_PRO_B50: True,
                DEV_BMG_E210: True,
                DEV_ARC_B580: True,
            },
        ),
        (
            "b60",
            {
                DEV_ARC_PRO_B70: True,
                DEV_ARC_PRO_B65: False,
                DEV_ARC_PRO_B60: True,
                DEV_ARC_PRO_B50: False,
                DEV_BMG_E210: True,
                DEV_ARC_B580: False,
            },
        ),
        (
            "b580",
            {
                DEV_ARC_PRO_B70: True,
                DEV_ARC_PRO_B65: False,
                DEV_ARC_PRO_B60: False,
                DEV_ARC_PRO_B50: False,
                DEV_BMG_E210: False,
                DEV_ARC_B580: True,
            },
        ),
        (
            "b50",
            {
                DEV_ARC_PRO_B70: True,
                DEV_ARC_PRO_B65: False,
                DEV_ARC_PRO_B60: False,
                DEV_ARC_PRO_B50: True,
                DEV_BMG_E210: False,
                DEV_ARC_B580: False,
            },
        ),
        (
            "b70",
            {
                DEV_ARC_PRO_B70: True,
                DEV_ARC_PRO_B65: False,
                DEV_ARC_PRO_B60: False,
                DEV_ARC_PRO_B50: False,
                DEV_BMG_E210: False,
                DEV_ARC_B580: False,
            },
        ),
        (
            " \t b60 \t ,  b50  ",
            {
                DEV_ARC_PRO_B70: True,
                DEV_ARC_PRO_B65: False,
                DEV_ARC_PRO_B60: True,
                DEV_ARC_PRO_B50: True,
                DEV_BMG_E210: True,
                DEV_ARC_B580: False,
            },
        ),
        (
            ",unknown, , b580 , bogus,",
            {
                DEV_ARC_PRO_B70: True,
                DEV_ARC_PRO_B65: False,
                DEV_ARC_PRO_B60: False,
                DEV_ARC_PRO_B50: False,
                DEV_BMG_E210: False,
                DEV_ARC_B580: True,
            },
        ),
        (
            "unknown, \t bmg \t ,b50",
            {
                DEV_ARC_PRO_B70: True,
                DEV_ARC_PRO_B65: True,
                DEV_ARC_PRO_B60: True,
                DEV_ARC_PRO_B50: True,
                DEV_BMG_E210: True,
                DEV_ARC_B580: True,
            },
        ),
        (
            "foo,B60,b65",
            {
                DEV_ARC_PRO_B70: True,
                DEV_ARC_PRO_B65: False,
                DEV_ARC_PRO_B60: False,
                DEV_ARC_PRO_B50: False,
                DEV_BMG_E210: False,
                DEV_ARC_B580: False,
            },
        ),
    ],
)
def test_na3d_sku_allowed_tokens_and_multidevice(
    compiled_harness: Path, env_val: str | None, expected: dict[int, bool]
) -> None:
    env: dict[str, str] = {}
    if env_val is not None:
        env["OMNI_XPU_NA3D_SKU"] = env_val

    # Query all devices in a single process to validate multi-device policy caching.
    dev_args = [hex(d) for d in expected]
    out = run_harness(compiled_harness, ["na3d", *dev_args], env)
    for dev, want in expected.items():
        assert out[hex(dev)] is want, f"env={env_val!r} dev={hex(dev)}: got {out[hex(dev)]}, want {want}"


def test_na3d_sku_allowed_caching_and_early_guard(compiled_harness: Path) -> None:
    # Once initialized, mutating OMNI_XPU_NA3D_SKU does not alter the cached policy.
    mut = run_harness(compiled_harness, ["na3d_cache_mutation"], {"OMNI_XPU_NA3D_SKU": "b60"})
    assert mut == {
        "first_b65": False,
        "first_b60": True,
        "after_set_b65": False,
        "after_unset_b60": True,
    }

    # Calling with B70 returns via the fast path without initializing the static cache.
    guard = run_harness(compiled_harness, ["na3d_early_guard"], {})
    assert guard == {"b70_first": True, "b65_after": True}


def test_microbenchmark_constant_time_cached_lookup(compiled_harness: Path) -> None:
    """Measure before-and-after latency over 2,000,000 iterations with 33 and 83 env entries."""
    iterations = 2_000_000
    results: dict[int, dict] = {}

    for env_size in (33, 83):
        # Populate filler entries first so OMNI_XPU_* sit at the tail of environ.
        env = {f"BENCH_PAD_VAR_{i:03d}": f"value_{i:03d}" for i in range(env_size - 2)}
        env["OMNI_XPU_B65_AS"] = "b70"
        env["OMNI_XPU_NA3D_SKU"] = "bmg"
        assert len(env) == env_size
        results[env_size] = run_harness(compiled_harness, ["bench", str(iterations)], env)

    r33 = results[33]
    r83 = results[83]
    print(
        f"\n[microbench {iterations} iters]\n"
        f"  env=33: local_b65_mapping uncached={r33['uncached_b65_ns']:.2f} ns, "
        f"cached={r33['cached_b65_ns']:.2f} ns "
        f"({r33['uncached_b65_ns'] / r33['cached_b65_ns']:.1f}x); "
        f"na3d_sku_allowed uncached={r33['uncached_na3d_ns']:.2f} ns, "
        f"cached={r33['cached_na3d_ns']:.2f} ns "
        f"({r33['uncached_na3d_ns'] / r33['cached_na3d_ns']:.1f}x)\n"
        f"  env=83: local_b65_mapping uncached={r83['uncached_b65_ns']:.2f} ns, "
        f"cached={r83['cached_b65_ns']:.2f} ns "
        f"({r83['uncached_b65_ns'] / r83['cached_b65_ns']:.1f}x); "
        f"na3d_sku_allowed uncached={r83['uncached_na3d_ns']:.2f} ns, "
        f"cached={r83['cached_na3d_ns']:.2f} ns "
        f"({r83['uncached_na3d_ns'] / r83['cached_na3d_ns']:.1f}x)"
    )

    for env_size, res in results.items():
        assert res["uncached_b65_ns"] > res["cached_b65_ns"] * 5.0, (
            f"env={env_size}: expected >=5x speedup for local_b65_mapping, got {res}"
        )
        assert res["uncached_na3d_ns"] > res["cached_na3d_ns"] * 5.0, (
            f"env={env_size}: expected >=5x speedup for na3d_sku_allowed, got {res}"
        )

    # Confirm cached lookups do not scale with environment size (constant-time).
    assert abs(r83["cached_b65_ns"] - r33["cached_b65_ns"]) < 5.0, (
        f"Cached local_b65_mapping varied unexpectedly with env size: {r33} vs {r83}"
    )
    assert abs(r83["cached_na3d_ns"] - r33["cached_na3d_ns"]) < 5.0, (
        f"Cached na3d_sku_allowed varied unexpectedly with env size: {r33} vs {r83}"
    )
