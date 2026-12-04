"""Ablate HVAC features with a chronological validation split."""
import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from baseline import ROOT, TARGETS, features, scores


def make_features(frame):
    x = features(frame)
    time = pd.to_datetime(frame.timestamp, utc=True)
    order = pd.DataFrame({'household_id': frame.household_id, 'time': time}, index=frame.index).sort_values(['household_id', 'time'])
    idx = order.index
    groups = order.household_id
    previous = order.time.groupby(groups).diff().eq(pd.Timedelta(minutes=30))
    added = pd.DataFrame(index=idx)
    added['deadband'] = (frame.loc[idx, 'Indoor_CoolSetpoint'] - frame.loc[idx, 'Indoor_HeatSetpoint'])
    for column, name in [('Indoor_CoolSetpoint', 'cool'), ('Indoor_HeatSetpoint', 'heat')]:
        added[f'{name}_sp_change'] = frame.loc[idx, column].groupby(groups).diff().where(previous)
    # Restart rolling windows whenever observations are not 30 minutes apart.
    segments = (~previous).cumsum()
    for gap in ['cool_delta', 'heat_delta']:
        for hours in (2, 4):
            added[f'{gap}_{hours}h'] = x.loc[idx, gap].groupby(segments).transform(lambda s: s.rolling(hours * 2, min_periods=1).mean())
    return x.join(added)


def predict(xtrain, labels, xtest):
    output = {}
    for target in TARGETS:
        mask = labels[target].notna()
        model = lgb.LGBMRegressor(objective='regression_l1', n_estimators=300, learning_rate=.05, num_leaves=31, verbosity=-1, n_jobs=4, random_state=42)
        model.fit(xtrain.loc[mask], labels.loc[mask, target])
        p = model.predict(xtest)
        output[target] = p if target == TARGETS[0] else np.maximum(p, 0)
    return pd.DataFrame(output, index=xtest.index)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--submit', choices=['deadband', 'change', 'rolling', 'all'])
    args = parser.parse_args()
    train = pd.read_csv(ROOT / 'data/raw/train.csv')
    test = pd.read_csv(ROOT / 'data/raw/test.csv')
    combined = pd.concat([train, test], ignore_index=True)
    x = make_features(combined)
    dates = pd.to_datetime(train.timestamp, utc=True)
    fit_idx = train.index[dates < '2017-09-01']
    val_idx = train.index[dates >= '2017-09-01']
    extras = {'deadband': ['deadband'], 'change': ['cool_sp_change', 'heat_sp_change'], 'rolling': [f'{g}_{h}h' for g in ['cool_delta', 'heat_delta'] for h in (2, 4)]}
    base = [c for c in features(train).columns]
    variants = {**extras, 'all': sum(extras.values(), [])}
    for name, extra in ({} if args.submit else variants).items():
        pred = predict(x.loc[fit_idx, base + extra], train.loc[fit_idx], x.loc[val_idx, base + extra])
        print(name, json.dumps(scores(train.loc[val_idx], pred)), flush=True)
    if args.submit:
        cols = base + variants[args.submit]
        test_idx = combined.index[len(train):]
        pred = predict(x.loc[train.index, cols], train, x.loc[test_idx, cols])
        pred.index = test.index
        submission = pd.read_csv(ROOT / 'data/raw/sample_submission.csv', usecols=['id'])
        if not test.id.is_unique or not submission.id.is_unique:
            raise ValueError('IDs must be unique')
        out = submission.merge(pd.concat([test[['id']], pred], axis=1), on='id', how='left', validate='one_to_one')
        if len(out) != len(test) or not np.isfinite(out[TARGETS].to_numpy()).all() or (out[TARGETS[1:]] < 0).any().any():
            raise ValueError('Invalid submission')
        path = ROOT / f'submissions/lightgbm_hvac_{args.submit}.csv'
        out.to_csv(path, index=False)
        print('Saved', path, flush=True)


if __name__ == '__main__':
    main()
