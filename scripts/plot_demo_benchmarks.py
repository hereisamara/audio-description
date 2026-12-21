"""Rebuild README figures from measured, sanitized Studio job summaries."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def groups(job):
    import re
    sums = np.zeros(5)
    for stage in job['stages']:
        name = stage['name']
        k = (0 if name == 'asr' else 1 if re.search('visual_backend|ad_decisions|scene_fallback_visual', name)
             else 2 if re.search('ad_preparation|scene_fallback_preparation', name)
             else 3 if name in ['tts', 'scene_fallback_tts'] else 4)
        sums[k] += stage['seconds']
    sums[4] += max(0, job['total_seconds'] - sum(sums))
    return sums


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=Path('docs/benchmarks/results.json'))
    p.add_argument('--output', type=Path, default=Path('docs/assets'))
    args = p.parse_args()
    jobs = json.loads(args.results.read_text())['jobs']
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    labels = [j['label'].replace(' · ', '\n') for j in jobs]
    fig, ax = plt.subplots(figsize=(11.4, 4.7), layout='constrained')
    y = np.arange(len(jobs))
    data = np.stack([groups(j) for j in jobs])
    colors = ['#8fb8eb', '#aa97ed', '#ffc58a', '#8ef2c5', '#738398']
    left = np.zeros(len(jobs))
    for i, name in enumerate(['ASR', 'Vision', 'Cue preparation', 'TTS', 'Other']):
        ax.barh(y, data[:, i], left=left, label=name, color=colors[i], height=.55)
        left += data[:, i]
    for i, job in enumerate(jobs):
        ax.text(job['total_seconds']+3, i, f'{job["total_seconds"]:.2f} s', va='center', weight='bold')
    ax.set(yticks=y, yticklabels=labels, xlabel='Measured pipeline elapsed time (seconds)',
           xlim=(0, max(left)*1.2), title='Observed job runtimes · different models and hardware')
    ax.invert_yaxis()
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.04), ncol=5, frameon=False)
    ax.set_axisbelow(True)
    ax.grid(axis='x', alpha=.2)
    fig.savefig(args.output/'runtime-comparison.svg')
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4), layout='constrained')
    settings = [('llm_ad_eval', 'Local semantic judge\n0–5 · higher is better', 5, 1),
                ('detected_speech_overlap_seconds', 'Detected speech overlap\nseconds · lower is better', 4, 1),
                ('tts_fit_rate', 'Internal TTS fit\npercent · higher is better', 100, 100)]
    for ax, (key, title, maximum, factor) in zip(axes, settings):
        for i, job in enumerate(jobs):
            value = job['quality'][key]
            if value is None:
                ax.barh(i, maximum, height=.5, facecolor='none', edgecolor='#b9c1cd', linestyle='--')
                ax.text(maximum*.04, i, 'Not evaluated', va='center', color='#596477', fontsize=10)
            else:
                ax.barh(i, value*factor, height=.5, color='#77bba0')
                text = f'{value*factor:.1f}' + ('%' if factor == 100 else ' / 5' if key == 'llm_ad_eval' else ' s')
                ax.text(maximum*.04, i, text, va='center', weight='bold', fontsize=10)
        ax.set(yticks=y, yticklabels=labels if ax is axes[0] else [], xlim=(0, maximum*1.03), title=title)
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.grid(axis='x', alpha=.2)
    fig.suptitle('Separate quality checks · overlap and fit are not semantic accuracy', fontsize=14)
    fig.savefig(args.output/'quality-comparison.svg')
    plt.close(fig)
    for path in args.output.glob('*-comparison.svg'):
        path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')


if __name__ == '__main__':
    main()
