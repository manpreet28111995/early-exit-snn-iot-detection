"""E5a: feature noise and missing-feature robustness; E5b: unseen attack family (Mirai removed from training).
Usage: python run_robust.py <worker_id> <n_workers>   (seed 0, 9 folds for E5a; 7 folds for E5b)"""
import os, sys, json, time
import numpy as np, torch
torch.set_num_threads(1)
from common import *
from snn import *
from baselines import *
import run_experiments as R

K = 11
OUT = os.path.join(RES, 'runs_robust'); os.makedirs(OUT, exist_ok=True)
NOISE = (0.25, 0.5, 1.0)
MISS = (0.1, 0.3, 0.5)

def perturb(X, kind, level, seed):
    rng = np.random.RandomState(seed)
    if kind == 'clean': return X
    if kind == 'noise': return (X + rng.randn(*X.shape).astype(np.float32) * level).astype(np.float32)
    if kind == 'missing':
        mask = rng.rand(*X.shape) < level
        return np.where(mask, 0.0, X).astype(np.float32)   # standardised mean imputation

CONDS = [('clean', 0.0)] + [('noise', l) for l in NOISE] + [('missing', l) for l in MISS]

def setup(fold, drop_mirai=False):
    s = R.sample(); sp = R.split_lodo(s, fold)
    y = s['y']
    if drop_mirai:
        mirai = y >= 6
        sp['train'] = sp['train'] & ~mirai; sp['calb'] = sp['calb'] & ~mirai; sp['cald'] = sp['cald'] & ~mirai
    prep = Prep(False, s['cols']).fit(s['X'][sp['train']])
    X = np.zeros((len(y), prep.sel.sum()), np.float32)
    for k in ('train', 'test', 'calb', 'cald'):
        X[sp[k]] = prep.transform(s['X'][sp[k]])
    return s, sp, X, y

def snn_eval(net, X, y, sp, T, seed, cond_list, test_rows_mask=None):
    """Return rows for each perturbation with calibrated (eps=1%, device calibration, margin) exit and full-T metrics."""
    Zc, Oc = infer_snn(net, X[sp['cald']], T=T, seed=seed)
    conf_c, pred_c = margins(Zc); tau = conformal_threshold(disagreement_scores(conf_c, pred_c), 0.01)
    rows = []
    for kind, level in cond_list:
        Xt = perturb(X[sp['test']], kind, level, 123)
        Z, O = infer_snn(net, Xt, T=T, seed=seed)
        conf, pred = margins(Z); e = exit_step(conf, tau)
        i = np.arange(len(e)); P_full = softmax(Z[:, -1]); P_e = softmax(Z[i, e - 1])
        yt = y[sp['test']]
        mf = all_metrics(yt, P_full.argmax(1), 1 - P_full[:, 0]); me = all_metrics(yt, P_e.argmax(1), 1 - P_e[:, 0])
        Oe = O[i, e - 1]
        rows.append(dict(kind=kind, level=level, tau=tau, mean_exit=float(e.mean()), disagree=float((P_e.argmax(1) != P_full.argmax(1)).mean()),
                         disagree_bin=float(((P_e.argmax(1) > 0) != (P_full.argmax(1) > 0)).mean()),
                         energy_nj=float(energy_pj(Oe[:, 0], Oe[:, 1]).mean() / 1000), full_f1_bin=mf['macro_f1_bin'], full_tpr=mf.get('tpr_at_1fpr'),
                         full_f1_11=mf['macro_f1_11'], exit_f1_bin=me['macro_f1_bin'], exit_tpr=me.get('tpr_at_1fpr'), exit_f1_11=me['macro_f1_11']))
    return rows

def e5a(fold):
    s, sp, X, y = setup(fold); rows = []
    # SNN (per-step) and final-loss SNN: reuse trained weights from the main suite
    for v in ('snn_ps16', 'snn_fin16'):
        jid = f'tag-main_p-lodo_v-{v}_f-{fold}_s-0_j-0'
        net = LIFNet(X.shape[1], K, T=16); net.load_state_dict(torch.load(os.path.join(R.CACHE, jid + '.pt'))); net.eval()
        for r in snn_eval(net, X, y, sp, 16, 0, CONDS): r.update(model=v, fold=fold); rows.append(r)
    # MLP and LightGBM retrained with the main-suite seed
    mlp = train_mlp(X[sp['train']], y[sp['train']], K, 0, epochs=R.EPOCHS)
    lg = train_lgbm(X[sp['train']], y[sp['train']], K, 0)
    yt = y[sp['test']]
    for kind, level in CONDS:
        Xt = perturb(X[sp['test']], kind, level, 123)
        for name, P in (('mlp', softmax(mlp_logits(mlp, Xt))), ('lgbm', proba_full(lg, Xt, K))):
            m = all_metrics(yt, P.argmax(1), 1 - P[:, 0])
            rows.append(dict(model=name, fold=fold, kind=kind, level=level, full_f1_bin=m['macro_f1_bin'], full_tpr=m.get('tpr_at_1fpr'), full_f1_11=m['macro_f1_11']))
    return rows

def e5b(fold):
    s, sp, X, y = setup(fold, drop_mirai=True); rows = []
    yt = y[sp['test']]; mir = yt >= 6; ben = yt == 0
    def unseen_metrics(P):
        score = 1 - P[:, 0]; sel = mir | ben
        m = binary_metrics((yt[sel] > 0).astype(int), score[sel])
        pred_ben = P.argmax(1) == 0
        return dict(mirai_tpr_at_1fpr=m.get('tpr_at_1fpr'), mirai_auroc=m.get('auroc'), mirai_recall_argmax=float((~pred_ben[mir]).mean()),
                    benign_recall_argmax=float(pred_ben[ben].mean()), seen_attack_recall=float((~pred_ben[(yt > 0) & (yt < 6)]).mean()))
    net = train_snn(X[sp['train']], y[sp['train']], K, 0, epochs=R.EPOCHS)
    Zc, _ = infer_snn(net, X[sp['cald']]); cc, pc = margins(Zc); tau = conformal_threshold(disagreement_scores(cc, pc), 0.01)
    Z, O = infer_snn(net, X[sp['test']]); conf, pred = margins(Z); e = exit_step(conf, tau); i = np.arange(len(e))
    P = softmax(Z[:, -1]); r = unseen_metrics(P); Pe = softmax(Z[i, e - 1]); re_ = unseen_metrics(Pe)
    r.update(model='snn_ps16', fold=fold, mean_exit_mirai=float(e[mir].mean()), mean_exit_seen=float(e[~mir].mean()),
             disagree_mirai=float((Pe.argmax(1) != P.argmax(1))[mir].mean()), disagree_seen=float((Pe.argmax(1) != P.argmax(1))[~mir].mean()),
             exit_mirai_tpr_at_1fpr=re_['mirai_tpr_at_1fpr'], exit_mirai_recall_argmax=re_['mirai_recall_argmax'], tau=tau)
    rows.append(r)
    mlp = train_mlp(X[sp['train']], y[sp['train']], K, 0, epochs=R.EPOCHS)
    rows.append(dict(model='mlp', fold=fold, **unseen_metrics(softmax(mlp_logits(mlp, X[sp['test']])))))
    lg = train_lgbm(X[sp['train']], y[sp['train']], K, 0)
    rows.append(dict(model='lgbm', fold=fold, **unseen_metrics(proba_full(lg, X[sp['test']], K))))
    return rows

def main():
    wid, nw = int(sys.argv[1]), int(sys.argv[2])
    jobs = [('e5a', f) for f in range(9)] + [('e5b', f) for f in (0, 1, 3, 4, 5, 7, 8)]
    for kind, f in jobs[wid::nw]:
        fp = os.path.join(OUT, f'{kind}_f{f}.json')
        if os.path.exists(fp): continue
        t0 = time.time()
        try:
            rows = (e5a if kind == 'e5a' else e5b)(f)
        except Exception as ex:
            import traceback; R.log(f'FAILED {kind} {f}: {ex}\n{traceback.format_exc()}'); continue
        json.dump(rows, open(fp, 'w')); R.log(f'{kind} fold {f} done {time.time() - t0:.0f}s')

if __name__ == '__main__':
    main()
