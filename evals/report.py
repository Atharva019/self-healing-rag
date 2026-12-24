import csv
import sys
from collections import defaultdict
from statistics import mean


def report(path):
    with open(path, encoding='utf8') as stream:
        rows = list(csv.DictReader(stream))
    groups = defaultdict(list)
    for row in rows:
        groups[row['mode']].append(row)
    metrics = [key for key in ('hit1', 'hit5', 'coverage', 'ms', 'index_kib', 'correct',
                               'citation', 'faithfulness', 'deferred_correctly', 'refused',
                               'seconds', 'calls', 'first_token') if key in rows[0]]
    print('| mode | n |', ' | '.join(metrics), '|')
    print('|---' * (2 + len(metrics)) + '|')
    for mode, group in groups.items():
        cells = []
        for key in metrics:
            values = [float(r[key]) for r in group if r[key] != '']
            if not values:
                cells.append('—')
            elif key in {'ms', 'index_kib', 'seconds', 'calls', 'first_token'}:
                cells.append(f'{mean(values):.2f}')
            else:
                cells.append(f'{mean(values):.1%}')
        print('|', mode, '|', len(group), '|', ' | '.join(cells), '|')


if __name__ == '__main__':
    for path in sys.argv[1:]:
        report(path)
