"""Train LightGBM on augmented AS copies, predict BB test.
Usage: python model.py <variant A|B> [--clean]"""
import sys, json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import f1_score, classification_report
from common import D

VARIANT = sys.argv[1] if len(sys.argv) > 1 else 'A'
CLEAN = '--clean' in sys.argv
NFOLD = 5
CLASSES = ['cargo_transit', 'tanker_transit', 'sanctions_tanker', 'at_anchor', 'rendezvous_wait', 'drifting_breakdown',
           'trawling', 'longlining', 'purse_seining', 'research_survey', 'mpa_fishing', 'unlicensed_fishing', 'fuel_transfer',
           'catch_transshipment', 'rescue_assist', 'gps_spoofing', 'identity_swap', 'going_dark']
CI = {c: i for i, c in enumerate(CLASSES)}
FOC = {'PA', 'LR', 'MH', 'KM', 'TG', 'CM', 'GA'}
TE_CLASSES = ['sanctions_tanker', 'gps_spoofing', 'identity_swap', 'going_dark', 'unlicensed_fishing', 'mpa_fishing',
              'fuel_transfer', 'catch_transshipment', 'rendezvous_wait']

v = pd.read_csv(D + 'vessels.csv').set_index('ship_id')
rh = pd.read_csv(D + 'registry_history.csv')
pc = pd.read_csv(D + 'port_calls.csv').merge(pd.read_csv(D + 'ports.csv')[['port_id', 'kind']], on='port_id')
lab = pd.read_csv(D + 'train_labels.csv').set_index('ship_id').label


def side_features(ids, t0):
    o = pd.DataFrame(index=ids)
    s = v.reindex(ids)
    o['vtype'] = s.vessel_type
    o['flag'] = s.flag
    o['foc'] = s.flag.isin(FOC).astype(int)
    for c in ['length_m', 'gross_tonnage', 'year_built', 'has_imo']:
        o[c] = s[c]
    o['gt_per_len'] = s.gross_tonnage / s.length_m
    own = v.groupby('owner_id')
    o['owner_fleet'] = s.owner_id.map(own.size())
    o['owner_tanker_share'] = s.owner_id.map(own.vessel_type.apply(lambda x: (x == 'tanker').mean()))
    o['owner_fishing_share'] = s.owner_id.map(own.vessel_type.apply(lambda x: (x == 'fishing').mean()))
    o['owner_foc_share'] = s.owner_id.map(own.flag.apply(lambda x: x.isin(FOC).mean()))
    rr = rh.copy()
    rr['t'] = (pd.to_datetime(rr.date) - pd.Timestamp('1970-01-01')) // pd.Timedelta('1s')
    rr['t0'] = rr.ship_id.map(t0)
    rr['days_before'] = (rr.t0 - rr.t) / 86400
    rf = rr[rr.field == 'flag']
    o['reg_flag_chg'] = rf.groupby('ship_id').size().reindex(ids).fillna(0)
    o['reg_flag_chg_1y'] = rf[rf.days_before < 365].groupby('ship_id').size().reindex(ids).fillna(0)
    o['reg_flag_real_chg'] = rf[rf.old_value != rf.new_value].groupby('ship_id').size().reindex(ids).fillna(0)
    o['reg_to_foc'] = rf[rf.new_value.isin(FOC)].groupby('ship_id').size().reindex(ids).fillna(0)
    o['reg_name_chg'] = rr[rr.field == 'name'].groupby('ship_id').size().reindex(ids).fillna(0)
    o['reg_last_days'] = rr.groupby('ship_id').days_before.min().reindex(ids)
    o['owner_reg_mean'] = s.owner_id.map(rh.groupby('ship_id').size().reindex(v.index).fillna(0).groupby(v.owner_id).mean())
    p = pc.copy()
    p['arr'] = (pd.to_datetime(p.arrival) - pd.Timestamp('1970-01-01')) // pd.Timedelta('1s')
    p['dep'] = (pd.to_datetime(p.departure) - pd.Timestamp('1970-01-01')) // pd.Timedelta('1s')
    p['stay_h'] = (p.dep - p.arr) / 3600
    p['days_before'] = (p.ship_id.map(t0) - p.dep) / 86400
    g = p.groupby('ship_id')
    o['pc_n'] = g.size().reindex(ids).fillna(0)
    for k in ['commercial', 'fishing', 'offshore_anchorage']:
        o['pc_' + k] = p[p.kind == k].groupby('ship_id').size().reindex(ids).fillna(0)
    o['pc_stay_mean'] = g.stay_h.mean().reindex(ids)
    o['pc_last_days'] = g.days_before.min().reindex(ids)
    o['pc_nports'] = g.port_id.nunique().reindex(ids).fillna(0)
    return o


def build(feat_file, pair_file):
    f = pd.read_parquet(feat_file)
    pf = pd.read_parquet(pair_file)
    f = f.join(pf.drop(columns=['pr_best_partner']))
    for c in [c for c in f.columns if c.startswith('pr_')]:
        if c.startswith('pr_n') or c.startswith('pr_best_is') or c == 'pr_best_n':
            f[c] = f[c].fillna(0)
    f = f.join(side_features(f.index, f['_t0']))
    # partner context
    part = pf['pr_best_partner'].reindex(f.index)
    f['pr_partner_len'] = part.map(v.length_m)
    # destination kind
    ports = pd.read_csv(D + 'ports.csv').set_index('port_id')
    f['dest_kind'] = f.dest_mode.map(ports.kind)
    # clip location-proxy geography
    for c in [c for c in f.columns if c.startswith('d_')]:
        f[c] = f[c].clip(upper=150)
    for c in ['depth_med', 'depth_min']:
        f[c] = f[c].clip(upper=1500)
    for c in ['shore_med', 'shore_min', 'shore_max']:
        f[c] = f[c].clip(upper=300)
    f['cargo_like_speed'] = f.sog_q50 - np.where(f.vtype == 'tanker', 11.2, 13.0)
    drop = [c for c in f.columns if c.startswith('_')] + ['sea', 'dest_mode', 'n', 'gaps2h', 'gaps4h', 'gaps8h', 'T_far', 'nav_chg',
                                                         'dim_chg', 'fw_chg', 'cls_chg', 'dr_chg', 'dest_chg', 'jumps30', 'jumps60']
    f = f.drop(columns=[c for c in drop if c in f.columns])
    for c in ['vtype', 'flag', 'dest_kind']:
        f[c] = f[c].astype('category')
    return f


def relabel_B(X, y):
    """Map ambiguous training groups to the class descriptions."""
    y = y.copy()
    transit = y.isin(['cargo_transit', 'tanker_transit'])
    y[transit & (X.vtype == 'cargo')] = 'cargo_transit'
    y[transit & (X.vtype == 'tanker')] = 'tanker_transit'
    survey = (X.vtype == 'research') & (X.sog_q50.between(3.8, 5.4)) & (X.nav7 < 0.1)
    y[survey & y.isin(['trawling', 'research_survey'])] = 'research_survey'
    y[(X.vtype == 'fishing') & (y == 'research_survey')] = 'trawling'
    near_port_stop = (X.sog_q50 < 0.4) & (X.d_comm_min < 30)
    y[near_port_stop & y.isin(['at_anchor', 'rendezvous_wait'])] = 'at_anchor'
    return y


def owner_te(owner_tr, ytr, owner_q, m=10):
    prior = pd.get_dummies(ytr).reindex(columns=TE_CLASSES, fill_value=0).mean()
    d = pd.get_dummies(ytr).reindex(columns=TE_CLASSES, fill_value=0).astype(float)
    d['owner'] = owner_tr.values
    g = d.groupby('owner')
    cnt = g.size()
    te = (g.sum().add(prior * m)).div(cnt + m, axis=0)
    out = pd.DataFrame(index=owner_q.index)
    for c in TE_CLASSES:
        out['own_te_' + c] = owner_q.map(te[c]).fillna(prior[c]).values
    out['own_n_train'] = owner_q.map(cnt).fillna(0).values
    return out


PARAMS = dict(objective='multiclass', num_class=18, learning_rate=0.04, num_leaves=48, min_child_samples=25,
              feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, verbose=-1, num_threads=2)


def main():
    copies = [build('feat_train_s0.parquet', 'pairfeat_tr_s0.parquet'), build('feat_train_s1.parquet', 'pairfeat_tr_s1.parquet')]
    Xte = build('feat_test_s0.parquet', 'pairfeat_bb_s0.parquet')
    ids = copies[0].index
    y = lab.reindex(ids)
    if VARIANT == 'B':
        y = relabel_B(copies[0], y)
    owner = v.owner_id
    rng = np.random.default_rng(0)
    fold = pd.Series(rng.integers(0, NFOLD, len(ids)), index=ids)
    # out-of-fold owner target encoding
    te_tr = pd.concat([owner_te(owner.reindex(ids[fold != k]), y[fold != k], owner.reindex(ids[fold == k])).set_index(ids[fold == k]) for k in range(NFOLD)]).reindex(ids)
    te_te = owner_te(owner.reindex(ids), y, owner.reindex(Xte.index)).set_index(Xte.index)
    Xs = [c.join(te_tr) for c in copies]
    Xte = Xte.join(te_te)
    for c in ['vtype', 'flag', 'dest_kind']:
        cats = Xs[0][c].cat.categories.union(Xte[c].cat.categories)
        for X in Xs + [Xte]:
            X[c] = pd.Categorical(X[c].astype(object), categories=cats)
    cols = list(Xs[0].columns)
    yi = y.map(CI).values
    cw = pd.Series(yi).value_counts()
    w_cls = (len(yi) / (18 * cw)) ** 0.6
    w = pd.Series(yi).map(w_cls).values
    if CLEAN:
        prev = np.load(f'oof_{VARIANT}.npy')
        p_given = prev[np.arange(len(yi)), yi]
        conf = prev.max(1)
        noisy = (p_given < 0.08) & (conf > 0.6)
        print('down-weighting', noisy.sum(), 'likely-noisy labels')
        w = np.where(noisy, w * 0.15, w)
    oof = np.zeros((len(ids), 18))
    pte = np.zeros((len(Xte), 18))
    best_iters = []
    for k in range(NFOLD):
        tr = (fold != k).values
        va = (fold == k).values
        Xtr = pd.concat([X[cols][tr] for X in Xs])
        ytr = np.r_[yi[tr], yi[tr]]
        wtr = np.r_[w[tr], w[tr]]
        dtr = lgb.Dataset(Xtr, ytr, weight=wtr)
        dva = lgb.Dataset(Xs[0][cols][va], yi[va], weight=w[va])
        m = lgb.train(PARAMS, dtr, 1500, valid_sets=[dva], callbacks=[lgb.early_stopping(60, verbose=False)])
        best_iters.append(m.best_iteration)
        oof[va] = (m.predict(Xs[0][cols][va], num_iteration=m.best_iteration) + m.predict(Xs[1][cols][va], num_iteration=m.best_iteration)) / 2
        pte += m.predict(Xte[cols], num_iteration=m.best_iteration) / NFOLD
        print('fold', k, 'iters', m.best_iteration, 'f1', round(f1_score(yi[va], oof[va].argmax(1), average='macro'), 4), flush=True)
    tag = VARIANT + ('c' if CLEAN else '')
    print('OOF macro-F1', round(f1_score(yi, oof.argmax(1), average='macro'), 4))
    print(classification_report(yi, oof.argmax(1), target_names=CLASSES, digits=3))
    np.save(f'oof_{tag}.npy', oof)
    np.save(f'pte_{tag}.npy', pte)
    pd.Series(Xte.index).to_csv('test_ids.csv', index=False)
    np.save(f'y_{VARIANT}.npy', yi)
    imp = pd.Series(m.feature_importance('gain'), cols).sort_values(ascending=False)
    imp.to_csv(f'imp_{tag}.csv')
    print(imp.head(30).round(0).to_dict())


if __name__ == '__main__':
    main()
