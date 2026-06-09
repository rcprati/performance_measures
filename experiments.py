import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
C = dict(micro='#0072B2', macro='#D55E00',
         TL='#CC79A7', TP='#0072B2', TM='#E69F00')

def safe(num, den, fallback=0.0):
    return num / den if den > 1e-12 else fallback

def recall(tp, fp, fn, tn):      return safe(tp, tp + fn)
def specificity(tp, fp, fn, tn): return safe(tn, tn + fp)
def precision(tp, fp, fn, tn):   return safe(tp, tp + fp)
def f1(tp, fp, fn, tn):
    p, r = precision(tp,fp,fn,tn), recall(tp,fp,fn,tn)
    return safe(2*p*r, p+r)
def balanced_acc(tp, fp, fn, tn):
    return (recall(tp,fp,fn,tn) + specificity(tp,fp,fn,tn)) / 2
def mcc(tp, fp, fn, tn):
    d = np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    return safe(tp*tn - fp*fn, d)

# ── FIG 1: micro vs macro — ANALYTICAL (no sampling noise) ─────────────────
m = 4
R = np.array([[0.70,0.15,0.10,0.05],[0.10,0.75,0.10,0.05],
              [0.05,0.10,0.80,0.05],[0.05,0.05,0.10,0.80]])
pi_maj = np.linspace(0.25, 0.70, 80)
measures = {'Recall': recall, 'Balanced Acc.': balanced_acc,
            '$F_1$': f1, 'MCC': mcc}
results = {name: {'micro': [], 'macro': []} for name in measures}

for p1 in pi_maj:
    rest = (1 - p1) / (m - 1)
    pi = np.array([p1] + [rest]*(m-1))   # class priors

    # Analytical per-class counts (no sampling)
    # tp_j = R[j,j]*pi[j], fp_j = sum_{k!=j} R[k,j]*pi[k]
    # fn_j = (1-R[j,j])*pi[j], tn_j = 1 - tp_j - fp_j - fn_j
    tp = np.array([R[j,j]*pi[j]               for j in range(m)])
    fp = np.array([sum(R[k,j]*pi[k] for k in range(m) if k!=j) for j in range(m)])
    fn = np.array([(1-R[j,j])*pi[j]           for j in range(m)])
    tn = 1 - tp - fp - fn

    for name, meas in measures.items():
        mi = meas(tp.sum(), fp.sum(), fn.sum(), tn.sum())
        ma = np.mean([meas(tp[j], fp[j], fn[j], tn[j]) for j in range(m)])
        results[name]['micro'].append(mi)
        results[name]['macro'].append(ma)

fig1, axes = plt.subplots(2, 2, figsize=(8, 6))
axes = axes.ravel()
for ax, (name, res) in zip(axes, results.items()):
    ax.plot(pi_maj, res['micro'], color=C['micro'], lw=2, label='micro')
    ax.plot(pi_maj, res['macro'], color=C['macro'], lw=2, ls='--', label='macro')
    ax.set_title(name, fontsize=11)
    ax.set_xlabel('Majority-class prevalence $\\pi_1$')
    ax.set_ylabel('Measure value')
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
fig1.suptitle('Micro vs. macro under increasing class skew\n'
              '(4-class classifier; conditional rates fixed, analytical)', fontsize=11)
fig1.tight_layout()
fig1.savefig('/sessions/inspiring-ecstatic-allen/mnt/measures/fig_skew.pdf', bbox_inches='tight')
fig1.savefig('/sessions/inspiring-ecstatic-allen/mnt/measures/fig_skew.png', dpi=150, bbox_inches='tight')
print('fig1 saved')

# ── FIG 2: gap = Cov(w, M) ──────────────────────────────────────────────────
# Fully analytical: generate random R and pi, compute analytically
n_trials, m2 = 1200, 5
gaps_rec, covs_rec, gaps_f1, covs_f1 = [], [], [], []
for _ in range(n_trials):
    pi = rng.dirichlet(np.ones(m2))
    R2 = rng.dirichlet(np.ones(m2)*3, size=m2)
    tp = np.array([R2[j,j]*pi[j] for j in range(m2)])
    fp = np.array([sum(R2[k,j]*pi[k] for k in range(m2) if k!=j) for j in range(m2)])
    fn = np.array([(1-R2[j,j])*pi[j] for j in range(m2)])
    tn = 1 - tp - fp - fn
    for meas_fn, gaps, covs in [(recall,gaps_rec,covs_rec),(f1,gaps_f1,covs_f1)]:
        per_class = np.array([meas_fn(tp[j],fp[j],fn[j],tn[j]) for j in range(m2)])
        mi = meas_fn(tp.sum(),fp.sum(),fn.sum(),tn.sum())
        ma = per_class.mean()
        w = pi   # for recall denominator = tpos_j proportional to pi_j
        cov_val = np.cov(w, per_class, ddof=0)[0, 1]
        gaps.append(mi - ma); covs.append(cov_val)

fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
for ax, gaps, covs, title in [(ax1,gaps_rec,covs_rec,'Recall'),(ax2,gaps_f1,covs_f1,'$F_1$')]:
    ax.scatter(covs, gaps, alpha=0.2, s=12, color=C['micro'])
    lo = min(min(covs), min(gaps)) - 0.003
    hi = max(max(covs), max(gaps)) + 0.003
    ax.plot([lo,hi],[lo,hi], 'k--', lw=1.5, label='$y=x$')
    ax.set_xlabel(r'$\mathrm{Cov}(\mathbf{w},\mathbf{M})$')
    ax.set_ylabel(r'$M^{\mathrm{micro}} - M^{\mathrm{macro}}$')
    ax.set_title(title, fontsize=11); ax.legend(fontsize=9); ax.grid(alpha=0.3)
fig2.suptitle(r'Micro$-$macro gap $=$ Cov$(\mathbf{w},\mathbf{M})$ (Corollary 4)'
              '\n1200 random 5-class classifiers (analytical)', fontsize=11)
fig2.tight_layout()
fig2.savefig('/sessions/inspiring-ecstatic-allen/mnt/measures/fig_cov.pdf', bbox_inches='tight')
fig2.savefig('/sessions/inspiring-ecstatic-allen/mnt/measures/fig_cov.png', dpi=150, bbox_inches='tight')
print('fig2 saved')

# ── FIG 3: t-norm ordering — BOTH Y and Yh are SOFT ────────────────────────
# Key: t-norm differences only appear when both matrices are real-valued.
# Setup: Y = annotator-proportion matrix; Yh = smoothed predicted probabilities.
def t_goedel(a, b):  return np.minimum(a, b)
def t_product(a, b): return a * b
def t_luka(a, b):    return np.maximum(0.0, a + b - 1)

def fuzzy_f1_soft(Y, Yh, t_norm):
    TP = t_norm(Y, Yh)
    FP = t_norm(1.0 - Y, Yh)
    FN = t_norm(Y, 1.0 - Yh)
    tp, fp, fn = TP.sum(), FP.sum(), FN.sum()
    return safe(2*tp, 2*tp + fp + fn)

m3, n3 = 3, 800
R3 = np.array([[0.80,0.12,0.08],[0.10,0.78,0.12],[0.08,0.10,0.82]])
counts3 = np.full(m3, n3 // m3)

# Yh: soft predicted probabilities (noisy Dirichlet around predicted class)
Yh_rows = []
for j, cnt in enumerate(counts3):
    pred = rng.choice(m3, size=cnt, p=R3[j])   # hard prediction
    for p in pred:
        conc = np.ones(m3) * 0.5; conc[p] += 4.0
        Yh_rows.append(rng.dirichlet(conc))
Yh3 = np.vstack(Yh_rows)   # (n3, m3) soft

# Y: vary concentration from uncertain to crisp
alphas = np.linspace(0.1, 5.0, 50)
f1_TL, f1_TP, f1_TM = [], [], []
true_labels = np.concatenate([np.full(counts3[j], j) for j in range(m3)])

for alpha in alphas:
    Y_rows = []
    for j in range(m3):
        idx = np.where(true_labels == j)[0]
        conc = np.ones(m3) * (alpha * 0.3)
        conc[j] = alpha
        soft = rng.dirichlet(conc, size=len(idx))
        Y_rows.append((idx, soft))
    Y3 = np.zeros((n3, m3))
    for idx, soft in Y_rows:
        Y3[idx] = soft

    f1_TL.append(fuzzy_f1_soft(Y3, Yh3, t_goedel))
    f1_TP.append(fuzzy_f1_soft(Y3, Yh3, t_product))
    f1_TM.append(fuzzy_f1_soft(Y3, Yh3, t_luka))

fig3, ax = plt.subplots(figsize=(7, 4))
ax.plot(alphas, f1_TL, color='#CC79A7', lw=2.5, label=r'$T_L$ (Lukasiewicz)')
ax.plot(alphas, f1_TP, color='#0072B2', lw=2.5, ls='--', label=r'$T_P$ (Product)')
ax.plot(alphas, f1_TM, color='#E69F00', lw=2.5, ls=':', label=r'$T_M$ (Godel/min)')
ax.set_xlabel(r'Annotation concentration $\alpha$  (low = uncertain, high = crisp)')
ax.set_ylabel(r'Fuzzy $F_1$')
ax.set_title(r'$t$-norm ordering  $F_1^{T_L} \leq F_1^{T_P} \leq F_1^{T_M}$'
             '\n(3-class; soft Y and soft predicted probabilities)', fontsize=11)
ax.legend(fontsize=10); ax.grid(alpha=0.3)
fig3.tight_layout()
fig3.savefig('/sessions/inspiring-ecstatic-allen/mnt/measures/fig_tnorm.pdf', bbox_inches='tight')
fig3.savefig('/sessions/inspiring-ecstatic-allen/mnt/measures/fig_tnorm.png', dpi=150, bbox_inches='tight')
print('fig3 saved')
