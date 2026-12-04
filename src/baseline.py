"""Time-split HVAC baselines and optional full-data submission."""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ['indoor_temperature', 'cooling_energy', 'heating_energy', 'fan_energy']
WEIGHTS = np.array([.4, .2, .2, .2])


def features(df):
    t = pd.to_datetime(df.timestamp, utc=True)
    x = df[['household_id', 'Schedule', 'Indoor_CoolSetpoint', 'Indoor_HeatSetpoint', 'Outdoor_Temperature', 'Outdoor_Humidity']].copy()
    x['household_id'] = x.household_id.astype('category')
    x['Schedule'] = x.Schedule.fillna('missing').astype('category')
    x['hour'] = t.dt.hour + t.dt.minute / 60
    x['dayofweek'] = t.dt.dayofweek
    x['dayofyear'] = t.dt.dayofyear
    x['cool_delta'] = x.Outdoor_Temperature - x.Indoor_CoolSetpoint
    x['heat_delta'] = x.Indoor_HeatSetpoint - x.Outdoor_Temperature
    return x


def train_predict(train, valid, iterations):
    x = features(train)
    xv = features(valid)
    result = {}
    for target in TARGETS:
        mask = train[target].notna()
        model = lgb.LGBMRegressor(objective='regression_l1', n_estimators=iterations, learning_rate=.05, num_leaves=31, verbosity=-1, n_jobs=4, random_state=42)
        model.fit(x.loc[mask], train.loc[mask, target])
        pred = model.predict(xv)
        result[target] = np.maximum(pred, 0) if target != TARGETS[0] else pred
    return pd.DataFrame(result, index=valid.index)


def scores(actual, pred):
    values = {t: float((actual[t] - pred[t]).abs().mean()) for t in TARGETS}
    values['weighted_mae'] = float(sum(values[t] * w for t, w in zip(TARGETS, WEIGHTS)))
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--iterations', type=int, default=300)
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    train = pd.read_csv(ROOT / 'data/raw/train.csv')
    dates = pd.to_datetime(train.timestamp, utc=True)
    fit = train.loc[dates < '2017-09-01']
    val = train.loc[dates >= '2017-09-01']
    medians = fit[TARGETS].median()
    baseline = pd.DataFrame({t: np.full(len(val), medians[t]) for t in TARGETS}, index=val.index)
    print('Validation: train before 2017-09-01, validate September 2017', flush=True)
    print('Median:', json.dumps(scores(val, baseline)), flush=True)
    predictions = train_predict(fit, val, args.iterations)
    print('LightGBM:', json.dumps(scores(val, predictions)), flush=True)
    if args.submit:
        test = pd.read_csv(ROOT / 'data/raw/test.csv')
        predictions = train_predict(train, test, args.iterations)
        submission = pd.read_csv(ROOT / 'data/raw/sample_submission.csv', usecols=['id'])
        if not test.id.is_unique or not submission.id.is_unique:
            raise ValueError('IDs must be unique')
        output = submission.merge(pd.concat([test[['id']], predictions], axis=1), on='id', how='left', validate='one_to_one')
        if len(output) != len(test) or not np.isfinite(output[TARGETS].to_numpy()).all():
            raise ValueError('Missing IDs or non-finite predictions')
        path = ROOT / 'submissions/lightgbm_baseline.csv'
        output.to_csv(path, index=False)
        print(f'Saved {path}', flush=True)


if __name__ == '__main__':
    main()
