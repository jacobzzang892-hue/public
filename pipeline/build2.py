"""코트 영향력 지수: 1998-99 ~ 2026-27 전 시즌 계산.
사용: python3 -I build2.py <rawall_dir> <out_dir>
"""
import json, os, sys
import numpy as np
import pandas as pd

RAW, OUTD = sys.argv[1], sys.argv[2]
YEARS = list(range(1994, 2028))
IN_PROGRESS = {2027}
# 아래 상수는 kfit.py(2008-09~2025-26 전·후반기 신뢰도, 분산 분해)로 추정한 값
FULL_MIN_MP = 900      # 82경기 시즌 기준 최소 출전 분: 신뢰도 ρ(900)=900/(900+312)=0.74
K_ONOFF = 820          # 온·오프 수축 상수 (유효 표본 분)
WW_VAR = 0.0061        # 출전·결장 승률 차의 '참값' 분산 (관측 분산 0.0281 − 잡음 분산 0.0221)
K_REL = 312            # 박스스코어 축 신뢰도 ρ(m)=m/(m+K)
REP_TS = 4.0

def label(y): return f"{y-1}-{str(y)[2:]}"

# ---------------------------------------------------------------- 불러오기
def load(y):
    p = pd.read_parquet(f"{RAW}/player_box_{y}.parquet")
    p['game_date'] = pd.to_datetime(p['game_date'])
    p = p[(p.season_type == 2) & (p.game_date >= pd.Timestamp(f"{y-1}-08-01")) & (p.game_date <= pd.Timestamp(f"{y}-08-31"))].copy()
    tc = p.groupby('team_abbreviation').game_id.nunique()
    nba = set(tc[tc >= 0.5*tc.max()].index)
    p = p[p.team_abbreviation.isin(nba) & p.opponent_team_abbreviation.isin(nba)].copy()
    p['game_id'] = p['game_id'].astype(str)
    num = ['minutes','field_goals_made','field_goals_attempted','three_point_field_goals_made','three_point_field_goals_attempted',
           'free_throws_made','free_throws_attempted','offensive_rebounds','defensive_rebounds','rebounds','assists','steals',
           'blocks','turnovers','fouls','points','team_score','opponent_team_score']
    for c in num: p[c] = pd.to_numeric(p[c], errors='coerce').fillna(0.0)
    p['pm'] = pd.to_numeric(p['plus_minus'].astype(str).str.replace('+','',regex=False), errors='coerce')
    p['team_winner'] = p['team_winner'].astype(bool)
    # NBA컵 결승(정규시즌 기록 아님): 82경기를 넘긴 두 팀이 12월에 치른 맞대결
    cup = None
    tc = p.groupby('team_abbreviation').game_id.nunique()
    extra = list(tc[tc > tc.median()].index)
    if y >= 2024 and len(extra) == 2:
        m = p[(p.team_abbreviation == extra[0]) & (p.opponent_team_abbreviation == extra[1]) & (p.game_date.dt.month == 12) & (p.game_date.dt.day <= 20)]
        ids = m.game_id.unique()
        if len(ids) == 1:
            cup = ids[0]; p = p[p.game_id != cup]
    p = p.sort_values(['game_date', 'game_id'])
    return p, cup

def team_game(p, has_pm):
    p = p.copy(); p['pmf'] = p.pm.fillna(0)
    g = p.groupby(['game_id','team_abbreviation']).agg(
        tmp=('minutes','sum'), fgm=('field_goals_made','sum'), fga=('field_goals_attempted','sum'),
        tpa=('three_point_field_goals_attempted','sum'), fta=('free_throws_attempted','sum'),
        orb=('offensive_rebounds','sum'), drb=('defensive_rebounds','sum'), tov=('turnovers','sum'),
        spm=('pmf','sum'), pts=('team_score','first'), opp_pts=('opponent_team_score','first'), win=('team_winner','first'),
        opp=('opponent_team_abbreviation','first'), date=('game_date','first')).reset_index()
    o = g[['game_id','team_abbreviation','fga','tpa','fta','orb','drb','tov']].rename(
        columns={'team_abbreviation':'opp','fga':'o_fga','tpa':'o_tpa','fta':'o_fta','orb':'o_orb','drb':'o_drb','tov':'o_tov'})
    g = g.merge(o, on=['game_id','opp'])
    g['poss'] = 0.5*((g.fga+0.44*g.fta-g.orb+g.tov)+(g.o_fga+0.44*g.o_fta-g.o_orb+g.o_tov))
    g['glen'] = g.tmp/5.0
    # +/- 합이 5×마진과 맞는 경기만 온·오프에 쓴다 (기록 오류 경기 제외)
    g['pm_ok'] = has_pm & ((g.spm - 5*(g.pts - g.opp_pts)).abs() <= 1)
    return g

# ---------------------------------------------------------------- 집계
AGG = dict(
    name=('athlete_display_name','last'), team=('team_abbreviation','last'), pos=('athlete_position_abbreviation','last'),
    G=('game_id','nunique'), MP=('minutes','sum'), first=('game_date','min'), last=('game_date','max'),
    PTS=('points','sum'), REB=('rebounds','sum'), AST=('assists','sum'), STL=('steals','sum'), BLK=('blocks','sum'),
    TOV=('turnovers','sum'), FGM=('field_goals_made','sum'), FGA=('field_goals_attempted','sum'),
    TPM=('three_point_field_goals_made','sum'), TPA=('three_point_field_goals_attempted','sum'),
    FTM=('free_throws_made','sum'), FTA=('free_throws_attempted','sum'), ORB=('offensive_rebounds','sum'),
    DRB=('defensive_rebounds','sum'),
    PMk=('pm_k','sum'), MARGk=('marg_k','sum'), MPk=('mp_k','sum'), GLENk=('glen_k','sum'),
    T_mp=('T_tmp','sum'), T_fgm=('T_fgm','sum'), T_fga=('T_fga','sum'), T_fta=('T_fta','sum'), T_tov=('T_tov','sum'),
    T_drb=('T_drb','sum'), T_orb=('T_orb','sum'), T_poss=('T_poss','sum'),
    O_fga=('T_o_fga','sum'), O_tpa=('T_o_tpa','sum'), O_orb=('T_o_orb','sum'), O_drb=('T_o_drb','sum'))

def agg(df, keys=('athlete_id',)):
    return df.sort_values('game_date').groupby(list(keys)).agg(**AGG).reset_index()

def rates(a, lg_ts):
    a = a.copy()
    tsa = a.FGA + 0.44*a.FTA
    a['TS'] = 100*a.PTS/(2*tsa.replace(0, np.nan))
    a['EFG'] = 100*(a.FGM+0.5*a.TPM)/a.FGA.replace(0, np.nan)
    a['USG'] = 100*(a.FGA+0.44*a.FTA+a.TOV)*(a.T_mp/5)/(a.MP*(a.T_fga+0.44*a.T_fta+a.T_tov))
    a['AST_P'] = 100*a.AST/((a.MP/(a.T_mp/5))*a.T_fgm - a.FGM).replace(0, np.nan)
    a['TOV_P'] = 100*a.TOV/(tsa+a.TOV).replace(0, np.nan)
    a['ASTTO'] = a.AST/a.TOV.replace(0, np.nan)
    a['STL_P'] = 100*a.STL*(a.T_mp/5)/(a.MP*a.T_poss)
    a['BLK_P'] = 100*a.BLK*(a.T_mp/5)/(a.MP*(a.O_fga-a.O_tpa))
    a['DRB_P'] = 100*a.DRB*(a.T_mp/5)/(a.MP*(a.T_drb+a.O_orb))
    a['ORB_P'] = 100*a.ORB*(a.T_mp/5)/(a.MP*(a.T_orb+a.O_drb))
    a['rTS'] = a.TS - lg_ts
    a['PAR36'] = 36*(a.PTS - 2*(lg_ts-REP_TS)/100*tsa)/a.MP
    off_min = (a.GLENk - a.MPk).clip(lower=0)
    on = a.MPk > 1
    a['ON48'] = np.where(on, 48*a.PMk/a.MPk.clip(lower=1), np.nan)
    a['OFF48'] = np.where(on & (off_min > 1), 48*(a.MARGk - a.PMk)/off_min.clip(lower=1), np.nan)
    a['ONOFF'] = a.ON48 - a.OFF48
    neff = (a.MPk*off_min)/(a.MPk+off_min).replace(0, np.nan)
    a['ONOFF_S'] = (a.ONOFF*neff/(neff+K_ONOFF)).fillna(0)
    return a

def ww_shrink(f):
    """경험적 베이즈: 관측 승률 차 × σ²/(σ² + 잡음 분산), 잡음 분산 = p(1−p)(1/뛴 경기 + 1/빠진 경기)"""
    d = f.wp/f.gp - f.wm/f.gm.replace(0, np.nan)
    p = (f.wp + f.wm)/(f.gp + f.gm)
    nv = p*(1-p)*(1/f.gp + 1/f.gm.replace(0, np.nan))
    return (d*WW_VAR/(WW_VAR + nv)).fillna(0)

def season(y):
    p, cup = load(y)
    has_pm = bool(p.pm.notna().mean() > 0.5 and (p.pm.fillna(0) != 0).mean() > 0.3)
    g = team_game(p, has_pm)
    cols = ['tmp','fgm','fga','tpa','fta','orb','drb','tov','poss','glen','o_fga','o_tpa','o_orb','o_drb','pm_ok']
    p = p.merge(g[['game_id','team_abbreviation']+cols].rename(columns={c:'T_'+c for c in cols}), on=['game_id','team_abbreviation'])
    p['margin'] = p.team_score - p.opponent_team_score
    k = p['T_pm_ok'].astype(bool)
    p['pm_k'] = np.where(k, p.pm.fillna(0), 0.0)
    p['marg_k'] = np.where(k, p.margin, 0.0)
    p['mp_k'] = np.where(k, p.minutes, 0.0)
    p['glen_k'] = np.where(k, p.T_glen, 0.0)
    played = p[p.minutes > 0].copy()
    lg_ts = 100*g.pts.sum()/(2*(g.fga.sum()+0.44*g.fta.sum()))
    full = rates(agg(played), lg_ts)
    stint = rates(agg(played, ('athlete_id','team_abbreviation')), lg_ts)

    # 재적 기간: 첫 팀은 시즌 시작부터, 이후 팀은 그 팀 첫 출전일부터 다음 팀 첫 출전 전날까지
    s0 = g.date.min(); s1 = g.date.max() + pd.Timedelta(days=1)
    stint = stint.sort_values(['athlete_id','first']).reset_index(drop=True)
    stint['start'] = s0; stint['end'] = s1; stint['order'] = 0
    for aid, idx in stint.groupby('athlete_id').groups.items():
        idx = list(idx)
        for j, i in enumerate(idx):
            stint.loc[i, 'order'] = j
            stint.loc[i, 'start'] = s0 if j == 0 else stint.loc[i, 'first']
            stint.loc[i, 'end'] = stint.loc[idx[j+1], 'first'] if j+1 < len(idx) else s1
    pg = played.groupby(['athlete_id','team_abbreviation']).game_id.apply(set).to_dict()
    gt = {t: d for t, d in g.groupby('team_abbreviation')}
    rec = []
    for r in stint.itertuples():
        tg = gt[r.team_abbreviation]
        inside = tg[(tg.date >= r.start) & (tg.date < r.end)]
        outside = tg[~tg.index.isin(inside.index)]
        before = outside[outside.date < r.start]; after = outside[outside.date >= r.end]
        pl = pg.get((r.athlete_id, r.team_abbreviation), set())
        on = inside[inside.game_id.isin(pl)]; off = inside[~inside.game_id.isin(pl)]
        rec.append((len(on), int(on.win.sum()), len(off), int(off.win.sum()),
                    len(before), int(before.win.sum()), len(after), int(after.win.sum())))
    stint[['gp','wp','gm','wm','gb','wb','ga','wa']] = rec
    for f in (stint,):
        f['WW_S'] = ww_shrink(f)
    ww = stint.groupby('athlete_id')[['gp','wp','gm','wm']].sum().reset_index()
    full = full.merge(ww, on='athlete_id', how='left')
    full['WW_S'] = ww_shrink(full)
    full['nteams'] = full.athlete_id.map(stint.groupby('athlete_id').size())

    halves = None
    if has_pm and y not in IN_PROGRESS:
        cut = g.date.sort_values().iloc[len(g)//2]
        halves = (rates(agg(played[played.game_date < cut]), lg_ts), rates(agg(played[played.game_date >= cut]), lg_ts))
    team_games = int(g.groupby('team_abbreviation').game_id.nunique().median())
    min_mp = max(50, round(FULL_MIN_MP*team_games/82))
    return dict(y=y, full=full, stint=stint, halves=halves, lg_ts=lg_ts, g=g, team_games=team_games, has_pm=has_pm,
                min_mp=min_mp, cup=cup, pm_ok=float(g.pm_ok.mean()) if has_pm else 0.0)

# ---------------------------------------------------------------- 성분
BOX = ['shoot','play','defn','board']
def ref_stats(a, pool):
    keys = ['PAR36','AST_P','TOV_P','STL_P','BLK_P','DRB_P','ORB_P','ONOFF_S','WW_S']
    return {k: (a.loc[pool, k].mean(), a.loc[pool, k].std()) for k in keys}

def components(a, R, has_pm=True):
    Z = lambda k: (a[k] - R[k][0])/R[k][1]
    c = pd.DataFrame(index=a.index)
    c['shoot'] = Z('PAR36')
    c['play'] = 0.7*Z('AST_P') - 0.3*Z('TOV_P')
    c['defn'] = (Z('STL_P') + Z('BLK_P') + Z('DRB_P'))/3
    c['board'] = Z('ORB_P')
    c['team'] = (0.75*Z('ONOFF_S') + 0.25*Z('WW_S')) if has_pm else 0.0
    return c.fillna(0)

FEATS = BOX + ['prior']
def design(h1, h2, mn=300):
    pool = h1.MP >= mn
    R = ref_stats(h1.assign(WW_S=0.0), pool)
    c = components(h1.assign(WW_S=0.0), R)[BOX]
    c['prior'] = (h1.ONOFF_S - R['ONOFF_S'][0])/R['ONOFF_S'][1]
    m = h1[['athlete_id','MP']].join(c).merge(h2[['athlete_id','ONOFF_S','MP']], on='athlete_id', suffixes=('1','2'))
    m = m[(m.MP1 >= mn) & (m.MP2 >= mn)]
    t = (m.ONOFF_S - m.ONOFF_S.mean())/m.ONOFF_S.std()
    return m[FEATS].values, t.values, m.PTS.values if 'PTS' in m else None

def ridge(X, y, lam=5.0):
    return np.linalg.solve(X.T@X + lam*np.eye(X.shape[1]), X.T@y)

def r1(v, n=1):
    try:
        if v is None or pd.isna(v) or not np.isfinite(v): return None
    except TypeError:
        return None
    return round(float(v), n)

def main():
    os.makedirs(OUTD, exist_ok=True)
    S = {}
    for y in YEARS:
        S[y] = season(y)
        s = S[y]
        print(y, 'games', s['g'].game_id.nunique(), 'pm', s['has_pm'], 'pm_ok', round(s['pm_ok'], 3), 'cup', s['cup'], 'min_mp', s['min_mp'], flush=True)
    train = [y for y in YEARS if S[y]['halves'] is not None]
    D = {y: design(*S[y]['halves']) for y in train}
    # 한 시즌씩 빼고 학습 → 빠진 시즌에 시험
    cv, cv_box, cv_prior = [], [], []
    for te in train:
        X = np.vstack([D[y][0] for y in train if y != te]); T = np.concatenate([D[y][1] for y in train if y != te])
        b = ridge(X, T); Xt, Tt, _ = D[te]
        cv.append(np.corrcoef(Xt@b, Tt)[0,1])
        bb = ridge(X[:, :4], T); cv_box.append(np.corrcoef(Xt[:, :4]@bb, Tt)[0,1])
        cv_prior.append(np.corrcoef(Xt[:, 4], Tt)[0,1])
    ppg = []
    for y in train:
        h1, h2 = S[y]['halves']
        m = h1[['athlete_id','MP','PTS','G']].merge(h2[['athlete_id','ONOFF_S','MP']], on='athlete_id', suffixes=('1','2'))
        m = m[(m.MP1 >= 300) & (m.MP2 >= 300)]
        ppg.append(np.corrcoef(m.PTS/m.G, m.ONOFF_S)[0,1])
    X = np.vstack([D[y][0] for y in train]); T = np.concatenate([D[y][1] for y in train])
    beta = ridge(X, T); raw_w = dict(zip(FEATS, beta))
    w = {k: max(0.0, raw_w[k]) for k in BOX}; w['team'] = max(0.0, raw_w['prior'])
    tot = sum(w.values()); W = {k: round(v/tot, 3) for k, v in w.items()}
    print('weights', W, 'cv', np.mean(cv), np.mean(cv_box), np.mean(cv_prior), np.mean(ppg))

    seasons_meta, scores_by_year = [], {}
    for y in YEARS:
        s = S[y]; a = s['full']; st = s['stint']
        q = a.MP >= s['min_mp']
        R = ref_stats(a, q)
        c = components(a, R, s['has_pm'])
        cs = components(st, R, s['has_pm'])
        rel = a.MP/(a.MP + K_REL); rels = st.MP/(st.MP + K_REL)
        keys = list(W) if s['has_pm'] else BOX
        tw = sum(W[k] for k in keys)
        # 박스스코어 축은 출전 시간 신뢰도 ρ로, 팀 영향 축은 이미 각자 수축했으므로 그대로
        boxsum = sum(W[k]*c[k] for k in BOX)
        score = (rel*boxsum + (W['team']*c['team'] if s['has_pm'] else 0))/tw
        scores_by_year[y] = dict(zip(a.athlete_id.astype(int).astype(str), score.where(q)))
        def base(r, z, relv):
            return [r1(r.G, 0), int(round(r.MP)), r1(r.MP/r.G), r1(r.PTS/r.G), r1(r.REB/r.G), r1(r.AST/r.G), r1(r.STL/r.G),
                    r1(r.BLK/r.G), r1(r.TOV/r.G),
                    r1(100*r.FGM/r.FGA) if r.FGA else None, r1(100*r.TPM/r.TPA) if r.TPA else None,
                    r1(100*r.FTM/r.FTA) if r.FTA else None, r1(r.TPA/r.G), r1(r.FTA/r.G),
                    r1(r.TS), r1(r.EFG), r1(r.USG), r1(r.AST_P), r1(r.TOV_P), r1(r.ASTTO, 2), r1(r.STL_P), r1(r.BLK_P),
                    r1(r.DRB_P), r1(r.ORB_P), r1(r.PAR36),
                    r1(r.ON48) if s['has_pm'] else None, r1(r.OFF48) if s['has_pm'] else None,
                    r1(r.ONOFF) if s['has_pm'] else None, r1(r.ONOFF_S) if s['has_pm'] else None,
                    int(r.gp), int(r.wp), int(r.gm), int(r.wm), r1(100*r.WW_S), round(float(relv), 3)] + \
                   [round(float(z[k]), 3) for k in ['shoot','play','defn','board','team']]
        rows = []
        for i, r in a.iterrows():
            rows.append([str(int(r.athlete_id)), r['name'], r.team, {'PG':'G','SG':'G','SF':'F','PF':'F'}.get(r.pos, r.pos or 'F'),
                         1 if q[i] else 0, int(r.nteams)] + base(r, c.loc[i], rel[i]))
        stints = {}
        for i, r in st.iterrows():
            aid = str(int(r.athlete_id))
            if a.loc[a.athlete_id == r.athlete_id, 'nteams'].iloc[0] < 2: continue
            stints.setdefault(aid, []).append([r.team_abbreviation, str(r['first'].date()), str(r['last'].date()),
                                               int(r.gb), int(r.wb), int(r.ga), int(r.wa)] + base(r, cs.loc[i], rels[i]))
        g = s['g']
        meta = {'y': y, 'label': label(y), 'has_pm': s['has_pm'], 'in_progress': y in IN_PROGRESS,
                'lg_ts': round(float(s['lg_ts']), 2), 'games': int(g.game_id.nunique()),
                'first': str(g.date.min().date()), 'last': str(g.date.max().date()), 'team_games': s['team_games'],
                'min_mp': int(s['min_mp']), 'n_qual': int(q.sum()), 'n_all': int(len(a)),
                'n_traded': len(stints), 'pm_ok': round(s['pm_ok'], 3), 'cup_excluded': s['cup'] is not None}
        with open(f"{OUTD}/s{y}.json", 'w') as fh:
            json.dump({'meta': meta, 'rows': rows, 'stints': stints}, fh, ensure_ascii=False, separators=(',', ':'))
        seasons_meta.append(meta)

    # 시즌 간 안정성: 연속한 두 시즌 모두 자격을 갖춘 선수
    def pair_r(fa, fb):
        rs, ns = [], 0
        for y in YEARS[:-1]:
            if y+1 in IN_PROGRESS: continue
            A, B = fa(y), fb(y+1)
            ids = [i for i in A if i in B and A[i] is not None and B[i] is not None and not pd.isna(A[i]) and not pd.isna(B[i])]
            if len(ids) > 30:
                rs.append(np.corrcoef([A[i] for i in ids], [B[i] for i in ids])[0,1]); ns += len(ids)
        return round(float(np.mean(rs)), 3), ns, len(rs)
    def col(y, k):
        a = S[y]['full']; q = a.MP >= S[y]['min_mp']
        if k == 'PPG': v = a.PTS/a.G
        elif k == 'WWD': v = a.wp/a.gp - a.wm/a.gm.replace(0, np.nan)
        else: v = a[k]
        return dict(zip(a.athlete_id.astype(int).astype(str), v.where(q)))
    pm_years = [y for y in YEARS if S[y]['has_pm']]
    def restrict(fn, years):
        return lambda y: fn(y) if (y in years) else {}
    stab = {
        'score': pair_r(lambda y: scores_by_year[y] if S[y]['has_pm'] else {}, lambda y: scores_by_year[y] if S[y]['has_pm'] else {}),
        'score_all': pair_r(lambda y: scores_by_year[y], lambda y: scores_by_year[y]),
        'PTS': pair_r(lambda y: col(y, 'PPG'), lambda y: col(y, 'PPG')),
        'ONOFF': pair_r(restrict(lambda y: col(y, 'ONOFF'), pm_years), restrict(lambda y: col(y, 'ONOFF'), pm_years)),
        'WW': pair_r(lambda y: col(y, 'WWD'), lambda y: col(y, 'WWD')),
    }
    print('stability', stab)
    meta = {'weights': W, 'raw_beta': {k: round(float(v), 3) for k, v in raw_w.items()},
            'cv': {'full': round(float(np.mean(cv)), 3), 'box': round(float(np.mean(cv_box)), 3),
                   'prior': round(float(np.mean(cv_prior)), 3), 'ppg': round(float(np.mean(ppg)), 3),
                   'full_min': round(float(np.min(cv)), 3), 'full_max': round(float(np.max(cv)), 3),
                   'n_seasons': len(train), 'n_obs': int(len(T)), 'train': [label(y) for y in train]},
            'stability': stab, 'params': {'K_ONOFF': K_ONOFF, 'WW_VAR': WW_VAR, 'K_REL': K_REL, 'REP_TS': REP_TS, 'MIN_MP': FULL_MIN_MP},
            'kfit': json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kfit.json'))) if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kfit.json')) else None,
            'seasons': seasons_meta}
    with open(f"{OUTD}/meta.json", 'w') as fh: json.dump(meta, fh, ensure_ascii=False, separators=(',', ':'))

if __name__ == '__main__':
    main()
