"""Thin, auditable adapter to the unmodified upstream Mat2Seq checkout."""

from __future__ import annotations

import hashlib
import importlib
import sys
from pathlib import Path

UPSTREAM_COMMIT = "207079f16742ea8a53847d9c80e8e533e8dde889"


class OfficialMat2SeqAdapter:
    """Convert pymatgen Structures using the public Mat2Seq code path."""

    def __init__(self, repository: str | Path):
        self.repository = Path(repository).resolve()
        commit_file = self.repository / ".git" / "HEAD"
        if not (self.repository / "mat2seq" / "_tokenizer.py").is_file():
            raise FileNotFoundError(f"Not a Mat2Seq checkout: {self.repository}")
        sys.path.insert(0, str(self.repository / "mat2seq"))
        try:
            benchmark = importlib.import_module("prepare_csv_benchmark")
            tokenizer_module = importlib.import_module("_tokenizer")
        finally:
            sys.path.pop(0)
        self._standard_cell = benchmark.standard_pymatgen_cell
        self._correct_zero = benchmark.correct_zero
        self._writer = benchmark.CifWriter
        self._tokenizer = tokenizer_module.CIFTokenizer()
        self.checkout_head = commit_file.read_text().strip() if commit_file.exists() else "unknown"

    def structure_to_text(self, structure) -> str:
        standardized = self._standard_cell(
            structure, to_primitive=False, symprec=1e-5
        )
        shifted = self._correct_zero(standardized)
        cif = str(
            self._writer(
                struct=shifted,
                symprec=0.1,
                angle_tolerance=5,
                pos_order=False,
                full_order=False,
            )
        )
        tokens = self._tokenizer.tokenize_cif(cif, max_length=0)
        return "".join(token for token in tokens if token != "<pad>").strip() + "\n"

    @staticmethod
    def adapter_sha256() -> str:
        return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
