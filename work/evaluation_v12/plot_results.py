from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/parcel_learning_v12'
r=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
names=['pretrained','real_aug','real_plus_synthetic']
labels=['Исходная модель','Реальные данные\nи аугментации','Реальные данные\nи синтетика']
values=[r['summaries'][n]['primary_mean']*100 for n in names]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12})
fig,ax=plt.subplots(figsize=(10.8,6.4),layout='constrained')
ax.bar(np.arange(3),values,color=['#8b9690','#4e7597','#28755a'],width=.60)
for i,n in enumerate(names):
 scores=[f['group_macro_exact_match']*100 for f in r['summaries'][n]['fits']]
 jitter=np.linspace(-.10,.10,len(scores)) if len(scores)>1 else [0]
 ax.scatter(i+np.asarray(jitter),scores,c='#182a22',edgecolors='white',linewidth=.7,s=42,zorder=3)
 ax.text(i,min(103,values[i]+3.0),f'{values[i]:.1f}%'.replace('.',','),ha='center',fontweight='bold',fontsize=14)
ax.set_ylim(0,110);ax.set_yticks(np.arange(0,101,20));ax.set_xticks(range(3),labels)
ax.set_ylabel('Точное чтение по группам, %')
ax.set_title('Чтение четырёх цифр из заданной области',loc='left',fontweight='bold',pad=18)
ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True)
fig.supxlabel('25 реальных кадров / 24 группы. Точки — отдельные повторы обучения.\nРазведочная проверка одного ПВЗ; область и ориентация заданы вручную.',fontsize=10)
fig.savefig(OUT/'comparison.png',dpi=180)
fig.savefig(OUT/'comparison.svg')
plt.close(fig)
print(OUT/'comparison.png')
