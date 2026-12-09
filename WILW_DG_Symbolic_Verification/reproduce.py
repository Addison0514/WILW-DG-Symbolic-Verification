"""Rebuild the six exact certificates, verify the reference data, and tabulate Appendix C."""
import gzip
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import gmpy2
import sympy

from check_columns import check
from compute_routh import compute

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "reference_sha256.json"


def verify_case(k, mode, hashes):
    stem = f"P{k}_{mode}"
    name = stem + ".json"
    summary = json.loads((ROOT / "certificates" / name).read_text())
    content = json.dumps(summary, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if hashlib.sha256(content).hexdigest() != hashes[stem]["summary_sha256"]:
        raise ValueError(f"{stem}: regenerated summary differs from the reference")
    filename = summary["polynomial_file"]
    digest = hashlib.sha256()
    with gzip.open(ROOT / "certificates" / filename, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != hashes[stem]["coefficients_sha256"]:
        raise ValueError(f"{stem}: regenerated integer coefficient arrays differ from the reference")
    print(f"{stem}: reference summary and all integer coefficients match.", flush=True)
    return summary


def write_table(cases):
    lines = [
        "| DG degree | Polynomial | Semidiscrete bidegree | Coefficients | RK3 bidegree | Coefficients |",
        "|---:|:---|:---:|---:|:---:|---:|",
    ]
    summary_lines = [
        "| DG degree | Characteristic polynomial degree | Highest degree in each variable (semidiscrete) | Coefficients tested | Highest degree in each variable (RK3) | Coefficients tested |",
        "|---:|---:|:---:|---:|:---:|---:|",
    ]
    grand_total = 0
    for k in (1, 2, 3):
        m = 2 * (k + 1)
        totals = [0, 0]
        keys = ["A0", "Aend"] + [f"D{j}" for j in range(1, m)]
        labels = ["$A_0$", "$A_m$"] + [f"$D_{j}$" for j in range(1, m)]
        for key, label in zip(keys, labels):
            cells = [str(k), label]
            for i, mode in enumerate(("semi", "full")):
                entry = cases[k, mode]["polynomials"][key]
                d, e = entry["degree"]
                count = entry["bernstein_count"]
                if count != (d + 1) * (e + 1) or int(entry["min_scaled"]) <= 0:
                    raise ValueError(f"P{k}_{mode}: inconsistent Bernstein data for {key}")
                cells.extend([f"({d}, {e})", f"{count:,}"])
                totals[i] += count
            lines.append("| " + " | ".join(cells) + " |")
        lines.append(f"| {k} | **Total** | | **{totals[0]:,}** | | **{totals[1]:,}** |")
        summary_cells = [str(k), str(m)]
        for mode, total in zip(("semi", "full"), totals):
            degrees = [cases[k, mode]["polynomials"][key]["degree"] for key in keys]
            max_eta = max(d for d, e in degrees)
            max_second = max(e for d, e in degrees)
            summary_cells.extend([f"({max_eta}, {max_second})", f"{total:,}"])
        summary_lines.append("| " + " | ".join(summary_cells) + " |")
        grand_total += sum(totals)
    (ROOT / "table_c1.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    target = ROOT / "appendix_c_table.md"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"table_c1.md and {target.name}: {grand_total:,} strictly positive Bernstein coefficients in six cases.")


def main():
    print(f"Python {platform.python_version()}, SymPy {sympy.__version__}, "
          f"gmpy2 {gmpy2.version()}, {gmpy2.mp_version()}", flush=True)
    hashes = json.loads(REFERENCE.read_text())
    cases = {}
    for k in (1, 2, 3):
        for mode in ("semi", "full"):
            compute(k, mode)
            cases[k, mode] = verify_case(k, mode, hashes)
    check()
    for script in ("check_paper_matrices.py", "check_characteristics.py",
                   "verify_minors.py", "verify_bernstein.py"):
        subprocess.run([sys.executable, str(ROOT / "manuscript_audit" / script)], check=True)
    write_table(cases)


if __name__ == "__main__":
    main()
