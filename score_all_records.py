"""Score the stored held-out predictions against every annotator record, and annotators against each other.

Uses the organiser's counting (every pair above IoU 0.5 is a match, counts are pooled over images).
Needs only the competition's training annotations; no image, no GPU.
"""
import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from src.data import annotation_rle, prepare_train
from src.metrics import overlap_matrix, score_matrices

SIZE = 2048
SEED = 20261110
SAMPLES = 1000


def load_predictions(path):
    masks = defaultdict(list)
    with open(path, newline='', encoding='utf8') as f:
        for row in csv.DictReader(f):
            masks[row['filament_id'].rsplit('_', 1)[0]].append(
                {'size': [SIZE, SIZE], 'counts': row['segmentation_rle'].encode('ascii')})
    return masks


def load_records(path):
    """Every annotator record of every observation: stem -> list of instance lists."""
    coco = json.loads(Path(path).read_text(encoding='utf8'))
    stem = {str(im['id']): Path(im['file_name']).stem for im in coco['images']}
    instances = {key: [] for key in stem}
    for ann in coco['annotations']:
        instances[str(ann['image_id'])].append(annotation_rle(ann, SIZE, SIZE))
    records = defaultdict(list)
    for key in sorted(stem):
        records[stem[key]].append(instances[key])
    return records


def counts(matrices):
    o = score_matrices(matrices)['official']
    return np.array([o['sum_iou'], o['tp'], o['fp'], o['fn']], dtype=float)


def pq(c):
    return float(c[0] / (c[1] + 0.5 * (c[2] + c[3])))


def report(rows):
    total = np.sum(rows, axis=0)
    return {'pq': round(pq(total), 4), 'sq': round(float(total[0] / total[1]), 4),
            'tp': int(total[1]), 'fp': int(total[2]), 'fn': int(total[3])}


def interval(values):
    return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-json', required=True)
    p.add_argument('--predictions', type=Path, default=here / 'report/held-out')
    p.add_argument('--output', type=Path, default=here / 'report/annotator-agreement.json')
    args = p.parse_args()

    medoid = {Path(r['filename']).stem: r for r in prepare_train(args.train_json)}
    records = load_records(args.train_json)
    names = list(medoid)
    fold = np.array([medoid[n]['fold'] for n in names])

    def against_medoid(n, masks):
        return counts([overlap_matrix(medoid[n]['rles'], masks[n])])

    def against_all(n, masks):
        return counts([overlap_matrix(r, masks[n]) for r in records[n]])

    masks = defaultdict(list)
    for i in range(5):
        part = load_predictions(args.predictions / f'score07-fold{i}.csv')
        if set(part) - {n for n, f in zip(names, fold) if f == i}:
            raise ValueError(f'fold {i} predicts images outside its held-out set')
        masks.update(part)
    med = np.array([against_medoid(n, masks) for n in names])
    every = np.array([against_all(n, masks) for n in names])
    out = {'observations': len(names), 'records': sum(map(len, records.values())),
           'score07_five_folds': {'medoid': report(med), 'every_record': report(every)}}

    rng = np.random.default_rng(SEED)
    draws = [rng.integers(0, len(names), len(names)) for _ in range(SAMPLES)]
    out['score07_five_folds']['medoid_minus_every_record_ci95'] = interval(
        [pq(med[d].sum(0)) - pq(every[d].sum(0)) for d in draws])

    several = [i for i, n in enumerate(names) if len(records[n]) > 1]
    human = np.array([counts([overlap_matrix(a, b) for x, a in enumerate(records[names[i]])
                              for y, b in enumerate(records[names[i]]) if x != y]) for i in several])
    model = every[several]
    draws = [rng.integers(0, len(several), len(several)) for _ in range(SAMPLES)]
    out['observations_with_several_annotators'] = {
        'observations': len(several),
        'annotator_against_annotator': {**report(human), 'ci95': interval([pq(human[d].sum(0)) for d in draws])},
        'model_against_annotators': {**report(model), 'ci95': interval([pq(model[d].sum(0)) for d in draws])},
        'model_minus_annotators_ci95': interval([pq(model[d].sum(0)) - pq(human[d].sum(0)) for d in draws])}

    hours = np.array([datetime.strptime(n[:14], '%Y%m%d%H%M%S').timestamp() for n in names]) / 3600
    gap = np.array([np.abs(hours[fold != fold[i]] - hours[i]).min() for i in range(len(names))])
    out['nearest_training_image'] = {f'share_within_{h}_hours': round(float((gap <= h).mean()), 4) for h in (24, 72, 336)}
    for label, chosen in (('within_72_hours', gap <= 72), ('beyond_72_hours', gap > 72)):
        index = np.flatnonzero(chosen)
        draws = [rng.choice(index, len(index)) for _ in range(SAMPLES)]
        out['nearest_training_image'][label] = {'observations': len(index), **report(med[index]),
                                                'ci95': interval([pq(med[d].sum(0)) for d in draws])}

    for label, i in (('submitted-fold0', 0), ('semantic-unet-fold1', 1), ('yolo11-fold1', 1)):
        part = load_predictions(args.predictions / f'{label}.csv')
        held = [n for n, f in zip(names, fold) if f == i]
        out[label] = {'medoid': report([against_medoid(n, part) for n in held]),
                      'every_record': report([against_all(n, part) for n in held])}

    text = json.dumps(out, indent=2)
    args.output.write_text(text + '\n', encoding='utf8')
    print(text)


if __name__ == '__main__':
    main()
