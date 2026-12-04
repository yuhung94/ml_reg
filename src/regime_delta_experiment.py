"""Compare train-only regime rules and indoor-temperature residual forecasts."""
import json
import lightgbm as lgb
import numpy as np
import pandas as pd
from baseline import ROOT, TARGETS, scores
from hvac_features_experiment import make_features, predict


def model():
    return lgb.LGBMRegressor(objective='regression_l1', n_estimators=300, learning_rate=.05, num_leaves=31, verbosity=-1, n_jobs=4, random_state=42)


def main():
    df = pd.read_csv(ROOT / 'data/raw/train.csv')
    x = make_features(df)
    time = pd.to_datetime(df.timestamp, utc=True)
    tr = time < '2017-09-01'
    va = ~tr
    pred = predict(x.loc[tr], df.loc[tr], x.loc[va])
    print('direct', json.dumps(scores(df.loc[va], pred)), flush=True)
    # 2F bins, learned only from training, matching chart 12A's three states.
    bins = pd.DataFrame({'c': np.floor((x.cool_delta + 60) / 2), 'h': np.floor((x.heat_delta + 30) / 2)}, index=df.index)
    valid = df.cooling_energy.notna() & df.heating_energy.notna()
    states = np.where(df.cooling_energy.gt(0), 1, np.where(df.heating_energy.gt(0), 2, 0))
    both = df.cooling_energy.gt(0) & df.heating_energy.gt(0)
    table = bins.loc[tr & valid & ~both].copy()
    table['state'] = states[tr & valid & ~both]
    counts = table.groupby(['c', 'h']).state.value_counts().unstack(fill_value=0).reindex(columns=[0, 1, 2], fill_value=0)
    # Chart requires 20 total observations; low-coverage bins retain predictions.
    counts = counts[counts.sum(axis=1) >= 20]
    lookup = counts.idxmax(axis=1)
    keys = pd.MultiIndex.from_frame(bins.loc[va])
    rule = pd.Series(lookup.reindex(keys).to_numpy(), index=df.index[va])
    truth = pd.Series(states[va], index=df.index[va]).where(~both[va], 3)
    mask = valid[va] & rule.notna()
    print('rule_coverage', int(mask.sum()), 'of', int(valid[va].sum()), 'confusion', pd.crosstab(truth[mask], rule[mask]).to_json(), flush=True)
    gated = pred.copy()
    gated.loc[rule.isin([0, 2]), 'cooling_energy'] = 0
    gated.loc[rule.isin([0, 1]), 'heating_energy'] = 0
    print('gated', json.dumps(scores(df.loc[va], gated)), flush=True)
    # Predict residual from contemporaneous midpoint of setpoints, falling back to direct model when missing.
    anchor = (df.Indoor_CoolSetpoint + df.Indoor_HeatSetpoint) / 2
    mask = tr & df.indoor_temperature.notna() & anchor.notna()
    m = model(); m.fit(x.loc[mask], (df.indoor_temperature - anchor).loc[mask])
    residual = pred.copy(); residual['indoor_temperature'] = (anchor.loc[va] + m.predict(x.loc[va])).fillna(pred.indoor_temperature)
    print('setpoint_residual', json.dumps(scores(df.loc[va], residual)), flush=True)
    # Difference model has no target lag as feature. Integrate from last contiguous training observation.
    order = pd.DataFrame({'household': df.household_id, 'time': time, 'target': df.indoor_temperature}, index=df.index).sort_values(['household', 'time'])
    prev_time = order.groupby('household').time.shift()
    delta = order.target.groupby(order.household).diff().where(order.time.sub(prev_time).eq(pd.Timedelta(minutes=30)))
    mask = tr & delta.reindex(df.index).notna()
    m = model(); m.fit(x.loc[mask], delta.reindex(df.index).loc[mask])
    dv = pd.Series(m.predict(x.loc[va]), index=df.index[va])
    starts = order.loc[tr].groupby('household').tail(1).set_index('household')
    v = order.loc[va].copy(); v['delta'] = dv; v['direct'] = pred.indoor_temperature
    values = {}; seeded = 0
    for household, group in v.groupby('household', sort=False):
        prior = starts.loc[household] if household in starts.index else None
        last_time = prior['time'] if prior is not None else pd.NaT
        last = prior['target'] if prior is not None else np.nan
        for idx, row in group.iterrows():
            if pd.notna(last) and row.time - last_time == pd.Timedelta(minutes=30):
                last += row['delta']; seeded += 1
            else:
                last = row['direct']
            values[idx] = last; last_time = row.time
    recursive = pred.copy(); recursive['indoor_temperature'] = pd.Series(values).reindex(recursive.index)
    print('recursive', json.dumps(scores(df.loc[va], recursive)), 'integrated_rows', seeded, flush=True)

if __name__ == '__main__':
    main()
