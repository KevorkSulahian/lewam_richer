#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${DIR}/../.." && pwd)"
PYTHON_EXE="${PYTHON_EXE:-/home/hero/behavior-vla-from-first-principles/.venv/bin/python}"
RESULTS_DIR="${RESULTS_DIR:-${REPO_ROOT}/experiments/world_model_audit/results}"

echo "[1/3] Generating figures and generated/numbers.tex from ${RESULTS_DIR}..."
"${PYTHON_EXE}" "${DIR}/make_figures.py" --results-dir "${RESULTS_DIR}" --paper-dir "${DIR}"

echo "[2/3] Compiling paper.pdf with tectonic..."
(cd "${DIR}" && tectonic --keep-intermediates paper.tex)

echo "[3/3] Packaging self-contained arxiv_source.tar.gz (with \\pdfoutput=1 + paper.bbl)..."
STAGE="$(mktemp -d)"
trap 'rm -rf "${STAGE}"' EXIT
{ printf '\\pdfoutput=1\n'; cat "${DIR}/paper.tex"; } > "${STAGE}/paper.tex"
cp "${DIR}/references.bib" "${STAGE}/"
if [ -f "${DIR}/paper.bbl" ]; then
  cp "${DIR}/paper.bbl" "${STAGE}/"
fi
cp -r "${DIR}/figures" "${STAGE}/"
cp -r "${DIR}/generated" "${STAGE}/"
tar -czf "${DIR}/arxiv_source.tar.gz" -C "${STAGE}" .

echo "DONE: ${DIR}/paper.pdf and ${DIR}/arxiv_source.tar.gz"
