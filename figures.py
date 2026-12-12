"""Figures for the ROAM-Care paper from out/results_summary.json and out/trace_example.npz (grayscale)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy import stats

S = json.load(open('out/results_summary.json'))
os.makedirs('figures', exist_ok=True)
M = S['metrics']; C = S['coverage']; W = S['sweep']
GR = ['#000000', '#555555', '#8c8c8c', '#bdbdbd', '#e0e0e0']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.labelsize': 7.5, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'legend.fontsize': 6.8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.7, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7, 'savefig.dpi': 400,
                     'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03})


def err(c):
    return np.array([[c[0] - c[1]], [c[2] - c[0]]])


# --------------------------------------------------------------- coverage vs nominal
def fig_coverage():
    al = [0.05, 0.1, 0.2, 0.3]
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.75), sharey=False)
    mk = ['o', 's', '^', 'D']; names = ['BLE', 'Thread', 'LoRaWAN', 'NB-IoT']
    off = [-0.0012, -0.0004, 0.0004, 0.0012]
    for r in range(4):
        nom = [1 - a / 4 for a in al]
        emp = [C['%g' % a]['per_radio'][r] for a in al]
        ax[0].errorbar([n + off[r] for n in nom], [e[0] for e in emp], yerr=np.hstack([err(e) for e in emp]), fmt=mk[r],
                       ms=3.2, mfc='white' if r % 2 else GR[r], mec='black', mew=0.6, ecolor='black', elinewidth=0.6,
                       capsize=1.2, lw=0, label=names[r])
    lo, hi = 0.92, 1.0
    ax[0].plot([lo, hi], [lo, hi], ls='--', color='black', lw=0.7)
    ax[0].set_xlim(0.92, 0.995); ax[0].set_ylim(0.92, 1.003)
    ax[0].set_xlabel('Nominal per-radio level $1-\\alpha/4$'); ax[0].set_ylabel('Empirical coverage')
    fig.legend(*ax[0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.5, 0.98), ncol=4, frameon=False,
               handletextpad=0.2, columnspacing=0.9)
    nomj = [1 - a for a in al]
    ej = [C['%g' % a]['joint'] for a in al]
    ax[1].errorbar(nomj, [e[0] for e in ej], yerr=np.hstack([err(e) for e in ej]), fmt='o', ms=3.4, mfc='black', mec='black',
                   ecolor='black', elinewidth=0.6, capsize=1.2, lw=0)
    ax[1].plot([0.65, 1], [0.65, 1], ls='--', color='black', lw=0.7)
    ax[1].set_xlim(0.66, 0.975); ax[1].set_ylim(0.66, 1.005)
    ax[1].set_xlabel('Nominal joint level $1-\\alpha$'); ax[1].set_ylabel('Joint coverage')
    ax[1].set_xticks([0.7, 0.8, 0.9]); ax[1].set_xticklabels(['0.70', '0.80', '0.90'])
    ax[0].set_xticks([0.93, 0.95, 0.97, 0.99]); ax[0].set_xticklabels(['0.93', '0.95', '0.97', '0.99'])
    fig.tight_layout(w_pad=1.0)
    fig.savefig('figures/fig_coverage.png'); plt.close(fig)


# --------------------------------------------------------------- Pareto
def sd(c):
    return np.array([[c[3]], [c[3]]]) if len(c) > 3 else err(c)


def fig_pareto():
    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    fam = [('RSSI-threshold', ['(6, 0)', '(10, 3)', '(14, 6)', '(18, 10)'], 'o', 'white', '-'),
           ('Conformal+priority', ['0.4', '0.3', '0.2', '0.1'], 's', '#8c8c8c', '--'),
           ('ROAM-Care', ['0.4', '0.3', '0.2', '0.1'], 'D', 'black', '-')]
    for name, pars, m, fc, ls in fam:
        P = [W['%s|%s' % (name, p)] for p in pars]
        x = [p['mj_pkt'][0] for p in P]; y = [p['outage'][0] for p in P]
        o = np.argsort(x)
        ax.plot(np.array(x)[o], np.array(y)[o], ls=ls, color='black', lw=0.7, zorder=1)
        for p, xx, yy, lab in zip(P, x, y, pars):
            ax.errorbar(xx, yy, xerr=sd(p['mj_pkt']), yerr=sd(p['outage']), fmt=m, ms=3.6, mfc=fc, mec='black', mew=0.6,
                        ecolor='#555555', elinewidth=0.5, capsize=1, zorder=2)
        ax.plot([], [], marker=m, ls=ls, color='black', mfc=fc, ms=3.6, lw=0.7, label=name)
    singles = [('LinUCB', 'v', 'white'), ('DQN', '^', 'white'), ('Neural-TS', 'P', '#bdbdbd')]
    for name, m, fc in singles:
        p = W['%s|None' % name]
        ax.errorbar(p['mj_pkt'][0], p['outage'][0], xerr=sd(p['mj_pkt']), yerr=sd(p['outage']), fmt=m, ms=4, mfc=fc,
                    mec='black', mew=0.6, ecolor='#555555', elinewidth=0.5, capsize=1)
        ax.plot([], [], marker=m, ls='', color='black', mfc=fc, ms=4, label=name)
    ax.set_xlabel('Energy per delivered report (mJ)'); ax.set_ylabel('Outage time (%)')
    ax.set_ylim(bottom=0)
    ax.legend(loc='upper right', frameon=False, ncol=2, columnspacing=0.8, handletextpad=0.3)
    nb = W['NB-IoT only|None']
    ax.text(0.99, 0.02, 'NB-IoT only: %.1f mJ, %.2f%%' % (nb['mj_pkt'][0], nb['outage'][0]), transform=ax.transAxes,
            ha='right', va='bottom', fontsize=6.3, style='italic')
    ax.margins(x=0.06)
    fig.savefig('figures/fig_pareto.png'); plt.close(fig)


# --------------------------------------------------------------- per-environment outage
POLS = [('RSSI-thr.', 'RSSI-threshold'), ('LinUCB', 'LinUCB'), ('DQN', 'DQN'), ('Neural-TS', 'Neural-TS'),
        ('NB-IoT only', 'NB-IoT only'), ('Conf.+prio.', 'Conformal+priority'), ('ROAM-Care', 'ROAM-Care')]


def fig_env():
    fig, ax = plt.subplots(1, 3, figsize=(3.5, 2.0), sharey=True)
    titles = ['Home', 'Street', 'Clinic']
    y = np.arange(len(POLS))[::-1]
    for e in range(3):
        vals = []; cis = []
        for _, p in POLS:
            ps = [t['env_out'][e] for t in M[p]['per_seed']]
            m = np.mean(ps); h = (stats.t.ppf(0.975, len(ps) - 1) * np.std(ps, ddof=1) / np.sqrt(len(ps))) if len(ps) > 1 else 0
            vals.append(m); cis.append(h)
        cols = ['black' if p == 'ROAM-Care' else ('#8c8c8c' if p == 'Conformal+priority' else '#d0d0d0') for _, p in POLS]
        ax[e].barh(y, vals, xerr=cis, color=cols, edgecolor='black', lw=0.5, height=0.7,
                   error_kw=dict(elinewidth=0.6, capsize=1.2))
        ax[e].set_title(titles[e], fontsize=7.5, pad=2)
        ax[e].set_xlim(0, max(np.array(vals) + np.array(cis)) * 1.15)
        ax[e].tick_params(axis='y', length=0)
        ax[e].xaxis.set_major_locator(MaxNLocator(nbins=2, steps=[1, 2, 5, 10]))
    ax[0].set_yticks(y); ax[0].set_yticklabels([n for n, _ in POLS])
    ax[1].set_xlabel('Outage time in environment (%)')
    fig.tight_layout(w_pad=1.4)
    fig.savefig('figures/fig_env.png'); plt.close(fig)


# --------------------------------------------------------------- radio share and energy parts
def fig_share():
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 1.9), sharey=True)
    y = np.arange(len(POLS))[::-1]
    radios = ['BLE', 'Thread', 'LoRaWAN', 'NB-IoT']
    hat = ['', '////', '', '....']
    fc = ['#ffffff', '#ffffff', '#8c8c8c', '#d0d0d0']
    left = np.zeros(len(POLS))
    for r in range(4):
        v = np.array([100 * M[p]['share'][r] for _, p in POLS])
        ax[0].barh(y, v, left=left, color=fc[r], hatch=hat[r], edgecolor='black', lw=0.5, height=0.7, label=radios[r])
        left += v
    ax[0].set_xlim(0, 100); ax[0].set_xlabel('Share of route time on each radio (%)')
    ax[0].set_yticks(y); ax[0].set_yticklabels([n for n, _ in POLS]); ax[0].tick_params(axis='y', length=0)
    ax[0].legend(ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False, handlelength=1.4, columnspacing=0.8)
    parts = ['Idle', 'Probing', 'Re-activation', 'Transmission', 'Overlap']
    pc = ['#000000', '#8c8c8c', '#ffffff', '#d0d0d0', '#555555']
    ph = ['', '', 'xxxx', '', '']
    left = np.zeros(len(POLS))
    for k in range(5):
        v = np.array([M[p]['parts'][k] for _, p in POLS])
        ax[1].barh(y, v, left=left, color=pc[k], hatch=ph[k], edgecolor='black', lw=0.5, height=0.7, label=parts[k])
        left += v
    ax[1].set_xscale('linear'); ax[1].set_xlabel('Energy per delivered report (mJ)')
    ax[1].set_xlim(0, max(left) * 1.04)
    ax[1].legend(ncol=5, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False, handlelength=1.4, columnspacing=0.8)
    fig.tight_layout(w_pad=1.0)
    fig.savefig('figures/fig_share.png'); plt.close(fig)


# --------------------------------------------------------------- example trace
def fig_trace():
    Z = np.load('out/trace_example.npz', allow_pickle=True)
    env = Z['env']; m = Z['m']; T = int(Z['T']); t = np.arange(T) / 60.0
    fig, ax = plt.subplots(4, 1, figsize=(7.0, 4.3), sharex=True,
                           gridspec_kw=dict(height_ratios=[2.0, 1.3, 0.9, 0.9], hspace=0.14))

    def shade(a):
        ch = np.flatnonzero(np.diff(env)) + 1; st = np.r_[0, ch]; en = np.r_[ch, T]
        for s_, e_ in zip(st, en):
            c = {0: '#ececec', 1: '#ffffff', 2: '#c8c8c8'}[int(env[s_])]
            a.axvspan(s_ / 60, e_ / 60, color=c, lw=0, zorder=0)
    ls = ['-', '--', ':', '-.']; lw = [0.55, 0.6, 0.9, 0.8]; names = ['BLE', 'Thread', 'LoRaWAN', 'NB-IoT']
    shade(ax[0])
    for r in range(4):
        ax[0].plot(t, np.clip(m[r], -40, 60), ls=ls[r], lw=lw[r], color='black', label=names[r])
    ax[0].axhline(0, color='black', lw=0.5)
    ax[0].set_ylabel('Margin (dB)'); ax[0].set_ylim(-42, 64)
    ax[0].legend(ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False, handlelength=2.2)
    shade(ax[1])
    dt = Z['dec_t'] / 60.0; U = Z['dec_U']
    for r in range(4):
        ax[1].step(dt, U[:, r], where='post', ls=ls[r], lw=lw[r] + 0.1, color='black')
    ax[1].axhline(0.2, color='#555555', lw=1.0, ls=(0, (1, 1)))
    ax[1].set_ylabel('Bound $U_r$'); ax[1].set_ylim(-0.05, 1.05)
    for k, (key, okey, lab) in enumerate((('act_rssi', 'out_rssi', 'RSSI-thr.'), ('act_roam', 'out_roam', 'ROAM-Care'))):
        a = ax[2 + k]; shade(a)
        act = Z[key].astype(float); act[act < 0] = np.nan
        a.step(t, act, where='post', color='black', lw=0.8)
        o = np.flatnonzero(Z[okey])
        a.scatter(t[o], np.full(len(o), -0.75), marker='|', s=14, color='black', lw=0.8)
        a.set_yticks([0, 1, 2, 3]); a.set_yticklabels(['BLE', 'Thr', 'LoRa', 'NB'], fontsize=6.3)
        a.set_ylim(-1.2, 3.4); a.set_ylabel(lab, fontsize=7)
    ax[3].set_xlabel('Time (min)'); ax[3].set_xlim(0, t[-1])
    fig.align_ylabels(ax)
    fig.savefig('figures/fig_trace.png'); plt.close(fig)


if __name__ == '__main__':
    fig_coverage(); fig_pareto(); fig_env(); fig_share()
    if os.path.exists('out/trace_example.npz'):
        fig_trace()
    print('figures written')


def fig_seeds():
    pols = [('RSSI-threshold', 'RSSI-threshold'), ('LinUCB', 'LinUCB'), ('DQN', 'DQN'), ('Neural-TS', 'Neural-TS'),
            ('Conformal+priority', 'Conformal+priority'), ('ROAM-Care', 'ROAM-Care')]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 1.9), sharey=True)
    y = np.arange(len(pols))[::-1]
    mk = ['o', 's', '^', 'D', 'v']
    for k, (key, lab) in enumerate((('outage', 'Outage time (%)'), ('mj_pkt', 'Energy per delivered report (mJ)'))):
        for i, (_, p) in enumerate(pols):
            vals = [t[key] for t in M[p]['per_seed']]
            for j, v in enumerate(vals):
                ax[k].scatter(v, y[i] + (j - 2) * 0.09, marker=mk[j % 5], s=12, facecolor='white' if j % 2 else '#777777',
                              edgecolor='black', lw=0.5, zorder=3)
            ax[k].plot([np.mean(vals)] * 2, [y[i] - 0.3, y[i] + 0.3], color='black', lw=1.4, zorder=2)
        ax[k].set_xlabel(lab); ax[k].set_xlim(left=0)
        ax[k].grid(axis='x', color='#dddddd', lw=0.5, zorder=0)
    ax[0].set_yticks(y); ax[0].set_yticklabels([n for n, _ in pols]); ax[0].tick_params(axis='y', length=0)
    fig.tight_layout(w_pad=1.0)
    fig.savefig('figures/fig_seeds.png'); plt.close(fig)


if os.path.exists('out/results_summary.json') and len(S['seeds']) > 1:
    fig_seeds()


def fig_cdf_calib():
    import glob as _g, pickle as _p
    runs = [_p.load(open(f, 'rb')) for f in sorted(_g.glob('out/seed*.pkl'))]
    X = json.load(open('out/extra.json'))
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.1))
    sty = [('RSSI-threshold', '-', 0.9, '#888888'), ('DQN', (0, (1, 1)), 0.9, 'black'), ('NB-IoT only', '-.', 0.9, 'black'),
           ('Conformal+priority', '--', 0.9, 'black'), ('ROAM-Care', '-', 1.4, 'black')]
    for p, ls, lw, col in sty:
        v = np.sort(np.concatenate([[100 * o['outage_s'] / o['T'] for o in r['results'][p]] for r in runs]))
        v = np.maximum(v, 0.003)
        ax[0].step(v, np.arange(1, len(v) + 1) / len(v), where='post', ls=ls, lw=lw, color=col, label=p)
    ax[0].set_xscale('log'); ax[0].set_xlim(0.003, 20); ax[0].set_ylim(0, 1.01)
    ax[0].set_xlabel('Per-route outage time (%)'); ax[0].set_ylabel('Share of routes')
    ax[0].legend(loc='lower right', bbox_to_anchor=(1.02, 0.0), frameon=False, fontsize=6.0, handlelength=2.0)
    if 'calib' in X:
        c = X['calib']; k = np.array(c['k'])
        ax[1].plot(k, c['joint'], 'o-', color='black', ms=3.5, lw=0.9, label='Joint coverage (mean)')
        ax[1].plot(k, c['p10'], 's--', color='black', mfc='white', ms=3.5, lw=0.8, label='Joint coverage (10th pct.)')
        ax[1].axhline(0.8, color='#777777', lw=0.7, ls=(0, (1, 1)))
        ax[1].set_xscale('log'); ax[1].set_xticks(k); ax[1].set_xticklabels([str(x) for x in k])
        ax[1].set_ylim(0.75, 1.01); ax[1].set_xlabel('Calibration routes'); ax[1].set_ylabel('Joint coverage')
        a2 = ax[1].twinx()
        a2.plot(k, 100 * np.array(c['excl']), '^:', color='#666666', ms=3.5, lw=0.9, label='Excluded decisions')
        a2.set_ylabel('Excluded radio decisions (%)'); a2.set_ylim(0, 105); a2.spines['top'].set_visible(False)
        h1, l1 = ax[1].get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
        ax[1].legend(h1 + h2, l1 + l2, loc='center right', frameon=False, fontsize=6.3)
        ax[1].text(k[-1], 0.805, 'nominal 0.8', ha='right', va='bottom', fontsize=6, color='#555555')
    fig.tight_layout(w_pad=1.5)
    fig.savefig('figures/fig_cdf_calib.png'); plt.close(fig)


if os.path.exists('out/extra.json'):
    fig_cdf_calib()
