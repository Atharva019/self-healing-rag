import csv
import sys
from collections import defaultdict
from statistics import mean


def report(path):
    with open(path, encoding='utf8') as stream:
        rows = list(csv.DictReader(stream))
    groups = defaultdict(list)
    for row in rows:
        if 'deferred_correctly' in row:
            case = int(row['id'])
            row['deferral'] = row['deferred_correctly'] if 63 <= case <= 67 else ''
            row['adversarial'] = row['deferred_correctly'] if 68 <= case <= 70 else ''
        groups[row['mode']].append(row)
    metrics = [key for key in ('hit1', 'hit5', 'coverage', 'ms', 'correct',
                               'citation', 'faithfulness', 'deferral', 'adversarial', 'refused',
                               'seconds', 'calls', 'first_token', 'error') if key in rows[0]]
    print('| mode | n |', ' | '.join(metrics), '|')
    print('|---' * (2 + len(metrics)) + '|')
    for mode, group in groups.items():
        cells = []
        for key in metrics:
            values = [float(r[key]) for r in group if r[key] != '']
            if not values:
                cells.append('—')
            elif key in {'ms', 'seconds', 'calls', 'first_token'}:
                cells.append(f'{mean(values):.2f}')
            else:
                cells.append(f'{mean(values):.1%}')
        print('|', mode, '|', len(group), '|', ' | '.join(cells), '|')


if __name__ == '__main__':
    for path in sys.argv[1:]:
        report(path)
