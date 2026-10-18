"""Export figures from recorded independent-seed study summaries."""
import argparse
import json
from pathlib import Path


def plot_report(report_path, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    report = json.loads(Path(report_path).read_text())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    names = list(report['conditions'])
    labels = ['Baseline', 'Observation\nnormalization', 'Observation + reward\nnormalization', 'Domain\nrandomization']
    colors = ['#64748b', '#8b5cf6', '#0891b2', '#059669']
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout='constrained')
    for index, name in enumerate(names):
        summary = report['conditions'][name]
        for ax, item in [(axes[0], summary), (axes[1], summary.get('robustness', {}).get('standing_duration_seconds', {})),
                         (axes[2], summary.get('robustness', {}).get('fell', {}))]:
            estimate, interval = item.get('estimate'), item.get('confidence_interval')
            if estimate is None:
                continue
            points = [value['estimate'] for value in item.get('per_training_seed', [])]
            ax.scatter(np.linspace(index-.12, index+.12, len(points)), points, s=28, alpha=.6, color=colors[index])
            if interval:
                ax.errorbar(index, estimate, yerr=[[estimate-interval['lower']], [interval['upper']-estimate]],
                            fmt='D', color=colors[index], markersize=6, capsize=5, linewidth=2)
            else:
                ax.scatter(index, estimate, marker='D', color=colors[index])
    for ax, title, ylabel in zip(axes, ['Native validation return', 'Healthy standing duration', 'Falls under validation scenarios'],
                                  ['Episode return', 'Seconds', 'Fraction of episodes']):
        ax.set_title(title, loc='left', fontsize=11, weight='bold')
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(len(names)), labels[:len(names)], fontsize=8)
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    axes[2].set_ylim(-.03, 1.05)
    figure.suptitle(f'Humanoid standing · {report["purpose"]} study · independent training seeds', fontsize=14)
    figure.supxlabel('Each dot is one trained policy averaged across validation seeds/scenarios. Diamonds: mean; bars: 95% training-seed bootstrap interval.\nSimulation only. Healthy height measures survival; recovery uses posture and velocity. Failed runs remain in the report.', fontsize=8)
    figure.savefig(output / 'standing-validation.png', dpi=180)
    figure.savefig(output / 'standing-validation.svg')
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plot_report(args.report, args.output)


if __name__ == '__main__':
    main()
