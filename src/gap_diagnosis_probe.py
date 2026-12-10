"""LB gap diagnosis probes (2026-12-10): setpoint variability vs heating use, Q4 prediction vs Q1 thermostat physics, DST check.
Run: .venv/bin/python src/gap_diagnosis_probe.py   (reads data/raw + submissions/lightgbm_p3_kalman_champion_inner_es.csv)"""
print("== probe1: setpoint variability vs heating use ==")
import pandas as pd, numpy as np
tr=pd.read_csv('data/raw/train.csv',parse_dates=['timestamp']); te=pd.read_csv('data/raw/test.csv',parse_dates=['timestamp'])
for d in (tr,te):
    d['m']=d.timestamp.dt.month; d['db']=d.Indoor_CoolSetpoint-d.Indoor_HeatSetpoint
tr=tr.dropna(subset=['indoor_temperature'])
# per hh-month: setpoint variability vs usage
def agg(d):
    g=d.groupby(['household_id','m'])
    r=pd.DataFrame({'hsp_std':g.Indoor_HeatSetpoint.std(),'csp_std':g.Indoor_CoolSetpoint.std(),
      'hsp_nuniq':g.Indoor_HeatSetpoint.nunique(),'csp_nuniq':g.Indoor_CoolSetpoint.nunique(),
      'hsp_mean':g.Indoor_HeatSetpoint.mean(),'csp_mean':g.Indoor_CoolSetpoint.mean(),'out':g.Outdoor_Temperature.mean(),
      'eq':g.db.apply(lambda x:(x==0).mean())})
    if 'heating_energy' in d:
        r['heat_on']=g.heating_energy.apply(lambda x:(x>0).mean()); r['cool_on']=g.cooling_energy.apply(lambda x:(x>0).mean())
        r['heat_mean']=g.heating_energy.mean(); r['in_mean']=g.indoor_temperature.mean()
    return r
A=agg(tr); B=agg(te)
print(A[['hsp_std','csp_std','hsp_nuniq','csp_nuniq','eq','heat_on','cool_on','heat_mean','out']].corr(method='spearman')[['heat_on','cool_on','heat_mean']].round(3))
# cold months only
C=A[A.out<55]
print('cold hh-months',len(C)); print(C[['hsp_std','csp_std','hsp_nuniq','csp_nuniq','eq','hsp_mean','heat_on','heat_mean']].corr(method='spearman')['heat_mean'].round(3))
C=C.assign(hvar=C.hsp_std>0.5)
print(C.groupby('hvar')[['heat_on','heat_mean']].describe().T.round(3))
# indoor vs setpoints
q1=tr[tr.m<=3]
for nm,dd in [('Q1',q1),('Sep',tr[tr.m==9])]:
    proj=np.clip(dd.indoor_temperature, dd.Indoor_HeatSetpoint, dd.Indoor_CoolSetpoint)
    print(nm,'MAE indoor vs clip-into-band', np.abs(dd.indoor_temperature-np.clip(dd.indoor_temperature,dd.Indoor_HeatSetpoint,np.maximum(dd.Indoor_HeatSetpoint,dd.Indoor_CoolSetpoint))).mean().round(3),
      ' |in-hsp| when heat>0', np.abs(dd.indoor_temperature-dd.Indoor_HeatSetpoint)[dd.heating_energy>0].mean().round(3),
      ' |in-csp| when cool>0', np.abs(dd.indoor_temperature-dd.Indoor_CoolSetpoint)[dd.cooling_energy>0].mean().round(3))
print('frac non-integer setpoint train/test', (tr.Indoor_HeatSetpoint%1!=0).mean().round(4),(te.Indoor_HeatSetpoint%1!=0).mean().round(4))
print("== probe2/3: Q4 pred vs Q1 truth, DST ==")
import pandas as pd, numpy as np
tr=pd.read_csv('data/raw/train.csv',parse_dates=['timestamp']).dropna(subset=['indoor_temperature'])
te=pd.read_csv('data/raw/test.csv',parse_dates=['timestamp'])
sub=pd.read_csv('submissions/lightgbm_p3_kalman_champion_inner_es.csv'); te=te.merge(sub,on='id')
tr['m']=tr.timestamp.dt.month; q1=tr[tr.m<=3]
q1hh=set(q1.household_id); te['q1']=te.household_id.isin(q1hh)
bins=[-20,30,40,50,60,70]
def st(d):
    r=d.indoor_temperature-d.Indoor_HeatSetpoint
    return pd.DataFrame({'r':r,'b':pd.cut(d.Outdoor_Temperature,bins)}).groupby('b',observed=True).r.agg(med='median',p_below1=lambda x:(x<-1).mean(),p_within1=lambda x:(x.abs()<=1).mean()).round(3)
print('Q1 truth (66hh)\n',st(q1)); print('Q4 pred, same 66hh\n',st(te[te.q1])); print('Q4 pred, 134 nonQ1 hh\n',st(te[~te.q1]))
# also Q2 (Apr-May) truth for nonQ1 hh to see their behaviour in mild-cold
q2=tr[(tr.m>=4)&(tr.m<=5)&(~tr.household_id.isin(q1hh))]; print('Apr-May truth nonQ1 hh\n',st(q2))
# DST: UTC hour of Sleep->Home transitions
def trans(d):
    d=d.sort_values(['household_id','timestamp']); prev=d.groupby('household_id').Schedule.shift()
    t=d[(prev=='Sleep')&(d.Schedule=='Home')]; return t
for nm,d,cut in [('test',te,'2017-11-05'),('train',tr,'2017-03-12')]:
    t=trans(d); h=t.timestamp.dt.hour+t.timestamp.dt.minute/60
    c=pd.Timestamp(cut,tz='UTC'); w=pd.Timedelta(days=21)
    a=t[(t.timestamp<c)&(t.timestamp>c-w)]; b=t[(t.timestamp>=c)&(t.timestamp<c+w)]
    ha=(a.timestamp.dt.hour+a.timestamp.dt.minute/60).groupby(a.household_id).median(); hb=(b.timestamp.dt.hour+b.timestamp.dt.minute/60).groupby(b.household_id).median()
    print(nm,'median per-hh shift of Sleep->Home UTC hour after DST change:', (hb-ha).dropna().median(), ' n hh',(hb-ha).dropna().size, ' share shifted ±1h', ((hb-ha).dropna().abs().between(0.5,1.5)).mean().round(3))
