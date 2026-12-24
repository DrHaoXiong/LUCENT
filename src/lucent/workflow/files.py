"""File formats and stable identifiers shared by workflow stages."""
import csv
import hashlib
import json
from dataclasses import asdict, is_dataclass

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identity(*parts):
    value = json.dumps(parts, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(value.encode()).hexdigest()


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _encode(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def write(path, value):
    with path.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, default=_encode, allow_nan=False, indent=2)
        stream.write('\n')


def read_table(path, required):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        columns = reader.fieldnames or []
        require(len(set(columns)) == len(columns), f'{path}: duplicate columns')
        missing = set(required.split()) - set(columns)
        require(not missing, f'{path}: missing columns {sorted(missing)}')
        result = []
        for i, row in enumerate(reader, 2):
            require(None not in row, f'{path}:{i}: too many fields')
            for name in required.split():
                value = row[name]
                require(value and value.strip() == value, f'{path}:{i}: invalid {name}')
            result.append(row)
        return result


def table(path, rows, columns):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns.split(), delimiter='\t',
                                extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
