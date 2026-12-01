#!/bin/sh
# Reproduce every numerical/symbolic check of PAPER_replica.tex.
# Usage: sh run_all.sh [path-to-python]   (default: python3)
# Single-threaded; at most one Python process at a time; total ~2 min on a laptop.
set -u
PY="${1:-python3}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd "$(dirname "$0")"
mkdir -p outputs
status=0
for s in check_quartic_blocks check_spectrum_exact check_D2_gain_law check_numeric_spectra check_haar_mc; do
  echo "== $s"
  start=$(date +%s)
  if "$PY" -B "$s.py" > "outputs/$s.txt" 2>&1; then r=OK; else r=FAIL; status=1; fi
  end=$(date +%s)
  echo "   $r ($((end-start)) s); $(grep -c '^PASS' "outputs/$s.txt") PASS, $(grep -c '^FAIL' "outputs/$s.txt") FAIL"
done
"$PY" -c "import sys,numpy,sympy,mpmath;print('python',sys.version.split()[0],'numpy',numpy.__version__,'sympy',sympy.__version__,'mpmath',mpmath.__version__)" > outputs/environment.txt || status=1
( cd .. && shasum -a 256 PAPER_replica.tex PAPER_replica.pdf anc/*.py anc/run_all.sh anc/README.md \
    anc/outputs/check_*.txt anc/outputs/environment.txt > anc/SHA256SUMS.tmp && \
    mv anc/SHA256SUMS.tmp anc/SHA256SUMS ) || { rm -f SHA256SUMS.tmp; status=1; }
echo "overall: $([ $status -eq 0 ] && echo ALL PASS || echo SOME FAILED)"
exit $status
