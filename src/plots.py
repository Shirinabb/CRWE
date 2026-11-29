from __future__ import annotations
import matplotlib.pyplot as plt

def plot_weights(times, model_names, W, outpath):
    plt.figure()
    for j, m in enumerate(model_names):
        plt.plot(times, W[:, j], label=m)
    plt.legend()
    plt.title('Online ensemble weights')
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def plot_pred_vs_true(times, y, pred_dict, yhat_ens, outpath):
    plt.figure()
    plt.plot(times, y, label='true')
    for k,v in pred_dict.items():
        plt.plot(times, v, alpha=0.6, label=k)
    plt.plot(times, yhat_ens, linewidth=2.0, label='ensemble')
    plt.legend()
    plt.title('Predictions vs True')
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def plot_metrics_bar(names, values, title, outpath):
    plt.figure()
    plt.bar(names, values)
    plt.title(title)
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()
