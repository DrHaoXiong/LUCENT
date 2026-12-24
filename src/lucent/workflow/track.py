"""W2. Track frozen source candidates, preserving unavailable target contexts."""
from collections import defaultdict

from .. import CountCalibrationConfig, SpatialData, test_hypothesis
from .files import identity, require
from .scan import score_rows


TRACK_COLUMNS = ('id channel_id ligand receptor sender receiver section_id donor_id sender_local '
                 'receiver_local evaluable reason n_edges n_receiver n_joint_positive_edges '
                 'score direction same_direction p seed')
SUMMARY_COLUMNS = ('nominated evaluable positive negative zero comparable concordant with_p '
                   'nominal coverage positive_yield positive_among_evaluable nominal_among_tested')


def nominate(rows, selection):
    for row in rows:
        if selection == 'all_evaluable':
            row['selected'] = row['evaluable']
        elif selection == 'screen_nominal':
            row['selected'] = row['evaluable'] and row['screen_p'] < .05
        elif selection == 'deep_bh':
            row['selected'] = row['deep_p'] is not None and row['BH'] < .05
        else:
            raise ValueError('Unknown tracking selection')
    return [row for row in rows if row['selected']]


def direction(score):
    if score is None:
        return None
    return 'positive' if score > 1e-12 else 'negative' if score < -1e-12 else 'zero'


def track(sample, selected, options):
    if not selected:
        return []
    data = SpatialData.load(sample.file)
    keys = ('id', 'channel_id', 'ligand', 'receptor', 'sender', 'receiver')
    targets = [{k: x[k] for k in keys} for x in selected]
    score_rows(data, sample.local, targets)
    inner, outer = options['budget']
    config = CountCalibrationConfig(inner_draws=inner, outer_draws=outer)
    for x, y in zip(selected, targets, strict=True):
        source_sign, sign = direction(x['score']), direction(y['score'])
        same = sign == source_sign if sign and source_sign != 'zero' else None
        y.update(section_id=sample.section_id, donor_id=sample.donor_id, p=None, seed=None,
                 sender_local=sample.local.get(x['sender']), receiver_local=sample.local.get(x['receiver']),
                 direction=sign, same_direction=same)
        if not y['evaluable'] or options['mode'] == 'scores':
            continue
        if not y['eligible']:
            y['p'] = 1.0
            continue
        seed = int(identity('tracking-v1', sample.section_id, x['id'])[:15], 16)
        cal = test_hypothesis(data, x['ligand'], x['receptor'], y['sender_local'], y['receiver_local'],
                              seed=seed, threads=1, sampler=options['sampler'], config=config)['calibration']
        require(cal['evaluable'] and cal['score'] == y['score'] and 0 < cal['p'] <= 1,
                f"Target calibration mismatch for {sample.section_id} / {x['id']}")
        y.update(p=cal['p'], seed=seed)
    return targets


def summarize(rows):
    """N includes missing targets. A score-only readout has no p-based denominator."""
    n = len(rows)
    ev = [x for x in rows if x['evaluable']]
    pos = sum(x['direction'] == 'positive' for x in ev)
    neg = sum(x['direction'] == 'negative' for x in ev)
    tested = [x for x in ev if x['p'] is not None]
    nom = sum(x['p'] < .05 for x in tested)
    return dict(nominated=n, evaluable=len(ev), positive=pos, negative=neg, zero=len(ev)-pos-neg,
                comparable=sum(x['same_direction'] is not None for x in ev),
                concordant=sum(x['same_direction'] is True for x in ev),
                with_p=len(tested), nominal=nom if tested else None,
                coverage=len(ev)/n if n else None, positive_yield=pos/n if n else None,
                positive_among_evaluable=pos/len(ev) if ev else None,
                nominal_among_tested=nom/len(tested) if tested else None)


def consistency(targets, selected, options):
    evidence, by_target = [], []
    by_unit = defaultdict(list)
    for s in targets:
        rows = track(s, selected, options)
        require([x['id'] for x in rows] == [x['id'] for x in selected], 'Incomplete target matrix')
        evidence.extend(rows)
        by_target.append(dict(section_id=s.section_id, donor_id=s.donor_id, **summarize(rows)))
        for row in rows:
            by_unit[row['id']].append(row)
    by_candidate = [dict(id=x['id'], channel_id=x['channel_id'], sender=x['sender'],
                         receiver=x['receiver'], **summarize(by_unit[x['id']])) for x in selected]
    return evidence, by_target, by_candidate
