"""Strict CSV record loading without implicit column or row repair."""

import csv
from pathlib import Path


def read_csv_records(path, *, required=(), skip_blank=False):
    """Yield header-bound string records, including BOM-aware UTF-8 input.

    Blank physical records are rejected unless the caller explicitly opts in
    to skipping them. Multiline quoted fields are handled by the native reader.
    """
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            header = next(reader, [])
            if (not header or any(not name for name in header)
                    or len(set(header)) != len(header)
                    or not set(required).issubset(header)):
                raise ValueError(f"Invalid CSV header: {path.name}")
            for row in reader:
                if not row and skip_blank:
                    continue
                if len(row) != len(header):
                    raise ValueError(f"Invalid CSV field count at line {reader.line_num}: {path.name}")
                yield dict(zip(header, row, strict=True))
        except csv.Error as error:
            raise ValueError(f"Invalid CSV at line {reader.line_num}: {path.name}") from error
