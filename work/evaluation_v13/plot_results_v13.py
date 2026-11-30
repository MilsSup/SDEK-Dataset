"""Generate publication charts for v13 learning curve and full-frame end-to-end results."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs' / 'parcel_learning_v13'


def main():
    r = json.loads((OUT / 'results.json').read_text(encoding='utf-8'))
    cs = r['curve_summaries']
    ff = r['ff_summaries']

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})

    # --- Chart 1: Low-data Learning Curve (K = 0, 1, 2, 4, 8, 16) ---
    fig, ax = plt.subplots(figsize=(10.5, 6.2), layout='constrained')
    ks = [1, 2, 4, 8, 16]
    xpos = np.arange(len(ks) + 1)  # 0 -> K=0, 1..5 -> K=1,2,4,8,16
    xlabels = ['0\n(без реал.)', '1', '2', '4', '8', '16']

    pre_val = cs['pretrained']['primary_mean'] * 100.0
    syn0_val = cs['synthetic_only']['primary_mean'] * 100.0
    syn0_min = cs['synthetic_only']['seed_min'] * 100.0
    syn0_max = cs['synthetic_only']['seed_max'] * 100.0

    real_means = [cs[f'real_aug_k{k}']['primary_mean'] * 100.0 for k in ks]
    real_mins = [cs[f'real_aug_k{k}']['seed_min'] * 100.0 for k in ks]
    real_maxs = [cs[f'real_aug_k{k}']['seed_max'] * 100.0 for k in ks]

    mix_means = [cs[f'real_plus_synthetic_k{k}']['primary_mean'] * 100.0 for k in ks]
    mix_mins = [cs[f'real_plus_synthetic_k{k}']['seed_min'] * 100.0 for k in ks]
    mix_maxs = [cs[f'real_plus_synthetic_k{k}']['seed_max'] * 100.0 for k in ks]

    ax.axhline(pre_val, color='#7d8882', linestyle='--', linewidth=1.8, label=f'Исходные веса EasyOCR ({pre_val:.1f}%)'.replace('.', ','))
    ax.errorbar([0], [syn0_val], yerr=[[syn0_val - syn0_min], [syn0_max - syn0_val]],
                fmt='D', color='#d97706', markersize=9, capsize=5, linewidth=2,
                label=f'Только синтетика v13 ({syn0_val:.1f}%)'.replace('.', ','), zorder=5)
    ax.annotate(f'{syn0_val:.1f}%'.replace('.', ','), (0, syn0_val), textcoords='offset points', xytext=(10, 6),
                fontweight='bold', color='#b45309')

    ax.fill_between(xpos[1:], real_mins, real_maxs, color='#4e7597', alpha=0.16)
    ax.plot(xpos[1:], real_means, marker='o', linewidth=2.4, markersize=7.5, color='#4e7597', label='Реальные + аугментации')
    ax.fill_between(xpos[1:], mix_mins, mix_maxs, color='#1b7f5a', alpha=0.18)
    ax.plot(xpos[1:], mix_means, marker='s', linewidth=2.6, markersize=7.5, color='#1b7f5a', label='Реальные + синтетика v13 (50/50)')

    for xi, rm, mm in zip(xpos[1:], real_means, mix_means):
        off_r = -15 if mm >= rm else 9
        off_m = 9 if mm >= rm else -15
        ax.annotate(f'{rm:.1f}%'.replace('.', ','), (xi, rm), textcoords='offset points', xytext=(0, off_r),
                    ha='center', fontsize=9.5, color='#2c4c69', fontweight='bold')
        ax.annotate(f'{mm:.1f}%'.replace('.', ','), (xi, mm), textcoords='offset points', xytext=(0, off_m),
                    ha='center', fontsize=9.5, color='#145c41', fontweight='bold')

    ax.set_xticks(xpos, xlabels)
    ax.set_ylim(45, 108)
    ax.set_yticks(np.arange(50, 101, 10))
    ax.set_xlabel('Число реальных посылок в обучающей выборке фолда (K)')
    ax.set_ylabel('Точное чтение по 24 группам, %')
    ax.set_title('Кривая обучения v13: нулевой и малоданный перенос на фото ПВЗ', loc='left', fontweight='bold', pad=14)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(loc='lower right', frameon=True)
    fig.supxlabel('25 реальных кадров / 24 группы (3 фолда × 3 seed). Закрашенная область — разброс по seed.', fontsize=9.5)
    fig.savefig(OUT / 'learning_curve.png', dpi=180)
    fig.savefig(OUT / 'learning_curve.svg')
    plt.close(fig)

    # --- Chart 2: Full-Frame End-to-End Comparison ---
    fig, ax = plt.subplots(figsize=(10.8, 6.2), layout='constrained')
    conds = ['proposals_pretrained_ocr', 'synthetic_only_e2e', 'real_aug_e2e', 'real_plus_synthetic_e2e']
    clabels = [
        'Предложения OpenCV\n+ исходный OCR',
        'Только синтетика v13\n(0 реал. в обучении)',
        'Реальные + аугмент.\n(полный кадр E2E)',
        'Реальные + синтетика v13\n(полный кадр E2E)',
    ]
    e2e_vals = [ff[c]['spatial_e2e_mean'] * 100.0 for c in conds]
    r8_vals = [ff[c]['recall_at_k_mean'] * 100.0 for c in conds]

    x = np.arange(len(conds))
    w = 0.35
    b1 = ax.bar(x - w / 2, r8_vals, width=w, color='#94a3b8', label='Локализация области (Recall@8)')
    b2 = ax.bar(x + w / 2, e2e_vals, width=w, color=['#64748b', '#d97706', '#4e7597', '#1b7f5a'],
                label='Итоговое точное чтение (попадание + 4 цифры)')

    for rect in b1:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 1.8, f'{h:.1f}%'.replace('.', ','), ha='center', fontsize=10)
    for rect in b2:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 1.8, f'{h:.1f}%'.replace('.', ','), ha='center', fontsize=10.5, fontweight='bold')

    ax.set_xticks(x, clabels)
    ax.set_ylim(0, 112)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_ylabel('Точность по 24 группам, %')
    ax.set_title('Сквозное чтение по полному кадру ПВЗ (без ручной разметки на тесте)', loc='left', fontweight='bold', pad=14)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(loc='upper left', frameon=True)
    fig.supxlabel('25 полных фотографий ПВЗ (960×1280 .. 2560×1920), автоматический поиск + чтение, 3 фолда × 3 seed.', fontsize=9.5)
    fig.savefig(OUT / 'fullframe_comparison.png', dpi=180)
    fig.savefig(OUT / 'fullframe_comparison.svg')
    plt.close(fig)
    print('PLOTTED', OUT / 'learning_curve.png', OUT / 'fullframe_comparison.png')


if __name__ == '__main__':
    main()
