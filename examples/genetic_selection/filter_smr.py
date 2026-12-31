"""Filter aligned SMR rows before lucent map. Missing tests never pass."""
import argparse
import csv
from pathlib import Path


def probability(value):
    x = float(value)
    if not 0 <= x <= 1:
        raise ValueError('expected a probability in [0, 1]')
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--smr-below', type=probability, default=0.05)
    parser.add_argument('--heidi-above', type=probability, default=0.05)
    args = parser.parse_args()
    with args.input.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not {'source', 'metric', 'score', 'HEIDI.P'} <= set(fields):
            parser.error('use the aligned SMR template')
        kept = []
        for row in reader:
            if None in row or row['source'] != 'SMR' or row['metric'] != 'SMR.P_adj':
                parser.error(f'expected adjusted SMR results at line {reader.line_num}')
            if any(row[k] in (None, '', 'NA', '.') for k in ('score', 'HEIDI.P')):
                continue
            p, heidi = probability(row['score']), probability(row['HEIDI.P'])
            if p < args.smr_below and heidi > args.heidi_above:
                kept.append(row)
    with args.output.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(kept)


if __name__ == '__main__':
    main()
