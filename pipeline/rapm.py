"""스틴트로 보정 득실(RAPM, 능형 회귀 보정 +/-)을 계산한다.

모형: 스틴트 i에서 100포제션당 홈 득실 y_i = c + Σ_홈 b_j − Σ_원정 b_k + 오차
      가중치 = 그 스틴트의 포제션 수, 벌점 λ·Σ b_j² (c는 벌점 없음)
b_j = 같이 뛴 동료와 상대 다섯 명을 동시에 고려했을 때 선수 j가 100포제션당 득실차에 더한 값.
선수 단위는 (선수, 소속팀)이다. 시즌 중 이적한 선수는 팀마다 따로 추정한다.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve

def load_stints(path):
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}

def frame(st, box, pace, pm_ok_games=None):
    """스틴트를 표 하나로: 홈·원정 선수 키, 포제션, 100포제션당 홈 득실, 날짜.
    쓰는 경기: 박스스코어와 출전 시간이 모두 맞고, 박스 +/-가 믿을 만한 경기라면 +/-까지 맞는 경기"""
    G = st['G'].astype(str)
    keep = st['D'] > 0
    clean = st['clean'].astype(bool)
    if 'minok' in st and pm_ok_games is not None:
        bad_box = np.array([g not in pm_ok_games for g in G])
        clean = clean | (st['minok'].astype(bool) & bad_box)
    keep &= clean
    team_of = {(g, a): t for g, a, t in zip(box.game_id, box.athlete_id, box.team_abbreviation)}
    date_of = dict(zip(box.game_id, box.game_date))
    rows = []
    for i in np.where(keep)[0]:
        g = G[i]
        ps = pace.get(g)
        if ps is None or not np.isfinite(ps): continue
        poss = st['D'][i] * ps
        if poss <= 0: continue
        h = [f"{a}|{team_of.get((g, a), '?')}" for a in st['H'][i]]
        a_ = [f"{a}|{team_of.get((g, a), '?')}" for a in st['A'][i]]
        if len(h) != 5 or len(a_) != 5: continue
        rows.append((g, date_of.get(g), h, a_, poss, 100.0 * (st['HP'][i] - st['AP'][i]) / poss, float(st['HP'][i]), float(st['AP'][i])))
    return pd.DataFrame(rows, columns=['g', 'date', 'H', 'A', 'poss', 'y', 'hp', 'ap'])

def design(df, keys=None):
    if keys is None:
        keys = sorted({k for L in df.H for k in L} | {k for L in df.A for k in L})
    idx = {k: j for j, k in enumerate(keys)}
    r, c, v = [], [], []
    for i, (H, A) in enumerate(zip(df.H, df.A)):
        for k in H:
            if k in idx: r.append(i); c.append(idx[k]); v.append(1.0)
        for k in A:
            if k in idx: r.append(i); c.append(idx[k]); v.append(-1.0)
    X = sparse.csr_matrix((v, (r, c)), shape=(len(df), len(keys)))
    return X, keys

def fit(df, lam, keys=None):
    X, keys = design(df, keys)
    w = df.poss.values; y = df.y.values
    n, p = X.shape
    Xa = sparse.hstack([X, sparse.csr_matrix(np.ones((n, 1)))]).tocsr()
    WX = Xa.multiply(w[:, None]).tocsr()
    A = (Xa.T @ WX).toarray()
    A[np.arange(p), np.arange(p)] += lam
    rhs = WX.T @ y
    sol = np.linalg.solve(A, rhs)
    return dict(zip(keys, sol[:p])), float(sol[p])

def predict(df, b, c):
    out = np.empty(len(df))
    for i, (H, A) in enumerate(zip(df.H, df.A)):
        out[i] = c + sum(b.get(k, 0.0) for k in H) - sum(b.get(k, 0.0) for k in A)
    return out

def exposure(df, b):
    """선수별 코트 위 포제션, 같이 뛴 동료 4명의 b 합 평균, 상대 5명의 b 합 평균 (포제션 가중)"""
    acc = {}
    for H, A, w in zip(df.H, df.A, df.poss):
        bh = [b.get(k, 0.0) for k in H]; ba = [b.get(k, 0.0) for k in A]
        sh, sa = sum(bh), sum(ba)
        for k, v in zip(H, bh):
            e = acc.setdefault(k, [0.0, 0.0, 0.0]); e[0] += w; e[1] += w * (sh - v); e[2] += w * sa
        for k, v in zip(A, ba):
            e = acc.setdefault(k, [0.0, 0.0, 0.0]); e[0] += w; e[1] += w * (sa - v); e[2] += w * sh
    return {k: (e[0], e[1] / e[0], e[2] / e[0]) for k, e in acc.items() if e[0] > 0}

def oncourt(df):
    """코트 위 레이팅 재료: 선수별 (코트 위 포제션, 그때 팀 득점, 그때 상대 득점, 같은 경기 벤치일 때 포제션·팀 득점·상대 득점)"""
    acc, tg = {}, {}
    for g, H, A, w, hp, ap in zip(df.g, df.H, df.A, df.poss, df.hp, df.ap):
        for keys, pf, pa in ((H, hp, ap), (A, ap, hp)):
            t = keys[0].split('|', 1)[1]
            e = tg.setdefault((g, t), [0.0, 0.0, 0.0]); e[0] += w; e[1] += pf; e[2] += pa
            for k in keys:
                a = acc.setdefault(k, [0.0, 0.0, 0.0, set()]); a[0] += w; a[1] += pf; a[2] += pa; a[3].add(g)
    out = {}
    for k, (w, pf, pa, gs) in acc.items():
        t = k.split('|', 1)[1]
        T = [tg[(g, t)] for g in gs if (g, t) in tg]
        tw = sum(x[0] for x in T); tpf = sum(x[1] for x in T); tpa = sum(x[2] for x in T)
        out[k] = (w, pf, pa, tw - w, tpf - pf, tpa - pa)
    return out
