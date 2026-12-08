"""Render P2.5 comparisons from archived summaries; no training or model selection."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont('/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc')
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
s3 = json.loads((ROOT/'results/honest_reeval/stage23_compare.json').read_text())['champions']['stage3']['inner']
p25 = json.loads((ROOT/'results/honest_reeval/p25_p3_compare.json').read_text())['p25']['inner']
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc').get_name(),'axes.unicode_minus':False,'font.size':11})
fig, axs = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
fig.suptitle('P2.5 週期特徵與重置：哪些證據支持改善？', fontsize=20, fontweight='bold')
ax=axs[0,0]
x=np.arange(2); width=.30
for label, data, shift, color in [('Stage 3',[s3[v]['wmae'] for v in ['va','vc']],-width/2,'#aab7c4'),('P2.5 Direct',[p25[v]['wmae'] for v in ['va','vc']],width/2,'#167d8d')]:
 b=ax.bar(x+shift,data,width,label=label,color=color)
 ax.bar_label(b,fmt='%.5f',padding=3,fontsize=10)
ax.set_xticks(x,['View A：冬季跨戶','View C：9 月前推']);ax.set_ylim(0,1.95);ax.set_ylabel('WMAE（越低越好）');ax.set_title('① 內層早停重評：整體改善');ax.legend(frameon=False)
ax=axs[0,1]
keys=['indoor_temperature','cooling_energy','heating_energy','fan_energy']; names=['室溫','冷氣','暖氣','風扇']; y=np.arange(4)
for view,shift,color in [('va',-.18,'#167d8d'),('vc',.18,'#e6a23c')]:
 vals=[(p25[view][k]-s3[view][k])/s3[view][k]*100 for k in keys]
 ax.barh(y+shift,vals,.32,label='View A' if view=='va' else 'View C',color=color)
 for i,v in enumerate(vals): ax.annotate(f'{v:+.2f}%',(v,i+shift),xytext=(4 if v>=0 else -4,0),textcoords='offset points',ha='left' if v>=0 else 'right',va='center',fontsize=9)
ax.axvline(0,color='#566573',lw=.8);ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlim(-8.5,1.8);ax.set_xlabel('相對 Stage 3 的 MAE 變化（負值較好）');ax.set_title('② 內層早停：各目標都有改善');ax.legend(frameon=False)
ax=axs[1,0]
labels=['啟動當步','啟動後 1–3 步','啟動後 ≥4 步','設定點變動當步','未啟動']; before=np.array([.90750,.72818,.67288,.93497,1.04025]);after=np.array([.82538,.62159,.58253,.87941,1.01927]);y=np.arange(len(labels))
ax.barh(y-.17,before,.32,color='#aab7c4',label='Stage 3');ax.barh(y+.17,after,.32,color='#167d8d',label='P2.5')
for i,(a,b) in enumerate(zip(before,after)): ax.text(max(a,b)+.012,i,f'{a:.3f} → {b:.3f}',va='center',fontsize=9)
ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,1.4);ax.set_xlabel('室溫 MAE（°F）');ax.set_title('③ 舊版 View A：依預測週期位置分組');ax.legend(frameon=False)
ax=axs[1,1];labels=['Stage 3 Direct','P2.5 Direct','P2.5 + Kalman']; vals=[1.68806,1.65101,1.61464];bars=ax.barh(np.arange(3),vals,color=['#aab7c4','#167d8d','#405c91']);ax.set_yticks(np.arange(3),labels);ax.invert_yaxis();ax.set_xlim(0,2.05);ax.bar_label(bars,fmt='%.5f',padding=4);ax.set_xlabel('Kaggle Public LB（越低越好）');ax.set_title('④ 舊版實測：模型整包比較')
fig.text(.5,-.015,'注意：③、④ 為原版（評分 fold 早停），①、② 為 inner 重評；組別非獨立消融。未驗證週期邊界精度。',ha='center',fontsize=10,color='#6b3d32')
out=ROOT/'results/p25_reset_analysis/p25_reset_evidence.png';fig.savefig(out,dpi=180,bbox_inches='tight');print(out)
