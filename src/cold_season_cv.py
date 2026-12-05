"""Three complementary validation views for the HVAC feature model."""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from baseline import ROOT, TARGETS, scores
from hvac_features_experiment import make_features, predict


def main():
    df = pd.read_csv(ROOT / 'data/raw/train.csv')
    x = make_features(df)
    t = pd.to_datetime(df.timestamp, utc=True)
    q1 = t.dt.month.le(3)
    households = np.sort(df.loc[q1, 'household_id'].unique())
    folds = GroupKFold(n_splits=5)
    predictions = []
    for fold, (_, held) in enumerate(folds.split(households, groups=households), 1):
        homes = households[held]
        val = q1 & df.household_id.isin(homes)
        tr = ~val
        assert not (tr & val).any()
        pred = predict(x.loc[tr], df.loc[tr], x.loc[val])
        predictions.append(pred)
        print(json.dumps({'view': 'A', 'fold': fold, 'households': homes.tolist(), 'train_rows': int(tr.sum()), 'val_rows': int(val.sum()), 'scores': scores(df.loc[val], pred)}), flush=True)
    pred = pd.concat(predictions).sort_index()
    assert pred.index.is_unique and set(pred.index) == set(df.index[q1])
    print(json.dumps({'view': 'A_pooled', 'val_rows': len(pred), 'scores': scores(df.loc[pred.index], pred)}), flush=True)
    for name, tr, val in [('B', ~q1, q1), ('C', t < '2017-09-01', t >= '2017-09-01')]:
        pred = predict(x.loc[tr], df.loc[tr], x.loc[val])
        print(json.dumps({'view': name, 'train_rows': int(tr.sum()), 'val_rows': int(val.sum()), 'scores': scores(df.loc[val], pred)}), flush=True)

if __name__ == '__main__':
    main()
