"""Mutation smoke test for the TV accountant: every injected bug must make a test fail.

Copies ``python/src/opendp/extras/tv`` to a temporary package, applies one
mutation at a time, and runs the fast deterministic tests against it.

    python tools/tv_mutation_check.py

For broader, automatic mutation testing use mutmut (Python, configured in
``python/setup.cfg``) and cargo-mutants (Rust, ``rust/.cargo/mutants.toml``).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "python" / "src" / "opendp" / "extras" / "tv"
TESTS = ROOT / "python" / "test" / "extras" / "tv"
FAST_TESTS = ["test_tv_accountant.py", "test_tv_region.py", "test_tv_local.py"]

# (name, file, original, mutated) or (name, file, [(original, mutated), ...], None): the bugs listed in the design
MUTATIONS = [
    (
        "drop the prod(1 - delta_i) factor",
        "_accountant.py",
        "return min(1.0, up(self.delta_inf + up(self.keep_up * fin, 2), 2))",
        "return min(1.0, up(self.delta_inf + fin, 2))",
    ),
    (
        # the grid keeps n_i * grid >= eps_i exactly: take the smallest spacing and drop that check
        "round epsilon down instead of up",
        "_accountant.py",
        [
            ("grid = max(e / n for e, n in zip(epsilons, mults))", "grid = min(e / n for e, n in zip(epsilons, mults))"),
            ("            while Fraction(n) * Fraction(grid) < Fraction(e):", "            while False:"),
        ],
        None,
    ),
    (
        "swap P0 and P1",
        "_region.py",
        "    return p_plus, 1.0 - beta, p_minus",
        "    return p_minus, 1.0 - beta, p_plus",
    ),
    (
        "shift the convolution index by one",
        "_accountant.py",
        "new[2 * n :] = np.logaddexp(new[2 * n :], logp + lp)",
        "new[2 * n - 1 : -1] = np.logaddexp(new[2 * n - 1 : -1], logp + lp)",
    ),
    (
        "forget to clamp eta",
        "_region.py",
        "    eta = min(eta, cap)\n",
        "",
    ),
]


def run_tests(src_root: Path) -> bool:
    """True when the test run passes."""
    with tempfile.TemporaryDirectory() as tests:
        for f in TESTS.glob("*.py"):
            if f.name != "__init__.py":
                shutil.copy(f, tests)
        for f in TESTS.glob("*.json"):
            shutil.copy(f, tests)
        env = dict(os.environ, OPENDP_HEADLESS="true", OPENDP_TEST_RELEASE="1", TV_HYPOTHESIS_EXAMPLES="50")
        env["PYTHONPATH"] = str(src_root)
        cmd = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", f"--rootdir={tests}", *FAST_TESTS]
        return subprocess.run(cmd, cwd=tests, env=env, capture_output=True).returncode == 0


def main() -> int:
    survived = []
    with tempfile.TemporaryDirectory() as tmp:
        # mirror the repository layout: the package reads ../../../VERSION
        src_root = Path(tmp) / "python" / "src"
        shutil.copytree(ROOT / "python" / "src" / "opendp", src_root / "opendp", ignore=shutil.ignore_patterns("lib", "*.pyd", "*.dll", "*.so"))
        shutil.copy(ROOT / "VERSION", Path(tmp) / "VERSION")
        target = src_root / "opendp" / "extras" / "tv"
        if not run_tests(src_root):
            print("baseline tests fail; fix them before mutation testing")
            return 2
        for name, fname, old, new in MUTATIONS:
            path = target / fname
            original = path.read_text(encoding="utf-8")
            edits = old if isinstance(old, list) else [(old, new)]
            if any(original.count(a) != 1 for a, _ in edits):
                print(f"[skip] {name}: pattern not found once in {fname}")
                survived.append(name)
                continue
            mutated = original
            for a, b in edits:
                mutated = mutated.replace(a, b)
            path.write_text(mutated, encoding="utf-8")
            killed = not run_tests(src_root)
            path.write_text(original, encoding="utf-8")
            print(f"[{'killed' if killed else 'SURVIVED'}] {name}")
            if not killed:
                survived.append(name)
    if survived:
        print(f"{len(survived)} mutation(s) survived: {survived}")
        return 1
    print("all mutations killed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
