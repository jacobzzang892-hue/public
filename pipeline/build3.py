"""코트 영향력 지수 v3: 상대 수준 보정 + 보정 득실(RAPM).
사용: python3 -I build3.py <rawall_dir> <out_dir> <stints_dir>
"""
import json, os, sys
import numpy as np
import pandas as pd

RAW, OUTD = sys.argv[1], sys.argv[2]
STD = sys.argv[3] if len(sys.argv) > 3 else None
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rapm as RP
import fd_infer as FI
PBP = os.environ.get('CII_PBP', os.path.join(os.path.dirname(os.path.abspath(RAW)), 'pbp'))
# 파울 득실 축 안의 비율: 범한 파울(적을수록 +) : 얻어낸 비슈팅 파울. exp_axes.py에서 세부 항목을 따로 넣은 회귀의 계수 비(0.074 : 0.061)
FOUL_W = (float(os.environ.get('CII_FW_PF', 0.29)), float(os.environ.get('CII_FW_FD', 0.71)))   # 출전 시간 축을 넣은 뒤 다시 회귀한 비율 (exp_axes.json foul_ratio_fit). 넣기 전은 0.55 : 0.45
YEARS = list(range(1994, 2028))
IN_PROGRESS = {int(os.environ.get("CII_IN_PROGRESS", 2027))}   # 진행 중인 시즌 (자동 갱신 대상)
# 아래 상수는 kfit.py(2008-09~2025-26 전·후반기 신뢰도, 분산 분해)로 추정한 값
FULL_MIN_MP = 900      # 82경기 시즌 기준 최소 출전 분: 신뢰도 ρ(900)=900/(900+312)=0.74
K_ONOFF = 820          # 온·오프 수축 상수 (유효 표본 분)
WW_VAR = 0.0061        # 출전·결장 승률 차의 '참값' 분산 (관측 분산 0.0281 − 잡음 분산 0.0221)
K_REL = float(os.environ.get('CII_KREL', 312))   # 박스스코어 축 신뢰도 ρ(m)=m/(m+K), kfit3.py로 추정
REP_TS = 4.0
LAM = float(os.environ.get('CII_LAM', 2000))   # RAPM 능형 벌점 (포제션 단위), cv로 고름
PBP_MIN_OK = 0.95      # 플레이바이플레이 품질 기준: 선수-경기 출전 시간이 박스와 1분 이내로 맞는 비율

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
    if cup is None and y in IN_PROGRESS:
        # 진행 중인 시즌은 경기 수로 결승을 가릴 수 없다 → 12월 5~20일에 그날 유일한 경기이고,
        # 두 팀 모두 5일 안에 '하루 2경기'인 날(준결승)에 뛰었으면 결승으로 본다 (2023-24 ~ 2025-26 결승 세 경기를 정확히 찾음)
        gg = p.drop_duplicates('game_id').copy(); gg['dd'] = gg.game_date.dt.normalize()
        cnt = gg.groupby('dd').game_id.nunique(); dd_team = set(zip(p.game_date.dt.normalize(), p.team_abbreviation))
        for r in gg[(gg.game_date.dt.month == 12) & (gg.game_date.dt.day >= 5) & (gg.game_date.dt.day <= 20)].itertuples():
            if cnt[r.dd] != 1: continue
            semi = [d for d in cnt.index if 0 < (r.dd - d).days <= 5 and cnt[d] == 2]
            if semi and all(any((d, t) in dd_team for d in semi) for t in (r.team_abbreviation, r.opponent_team_abbreviation)):
                cup = r.game_id; p = p[p.game_id != cup]; break
    p = p.sort_values(['game_date', 'game_id'])
    return p, cup

def team_game(p, has_pm):
    p = p.copy(); p['pmf'] = p.pm.fillna(0)
    g = p.groupby(['game_id','team_abbreviation']).agg(
        tmp=('minutes','sum'), fgm=('field_goals_made','sum'), fga=('field_goals_attempted','sum'),
        tpa=('three_point_field_goals_attempted','sum'), fta=('free_throws_attempted','sum'),
        orb=('offensive_rebounds','sum'), drb=('defensive_rebounds','sum'), tov=('turnovers','sum'),
        ast=('assists','sum'), stl=('steals','sum'), blk=('blocks','sum'), pf=('fouls','sum'),
        spm=('pmf','sum'), pts=('team_score','first'), opp_pts=('opponent_team_score','first'), win=('team_winner','first'),
        opp=('opponent_team_abbreviation','first'), date=('game_date','first')).reset_index()
    o = g[['game_id','team_abbreviation','fga','tpa','fta','orb','drb','tov','stl','blk','pf']].rename(
        columns={'team_abbreviation':'opp','fga':'o_fga','tpa':'o_tpa','fta':'o_fta','orb':'o_orb','drb':'o_drb','tov':'o_tov','stl':'o_stl','blk':'o_blk','pf':'o_pf'})
    g = g.merge(o, on=['game_id','opp'])
    g['poss'] = 0.5*((g.fga+0.44*g.fta-g.orb+g.tov)+(g.o_fga+0.44*g.o_fta-g.o_orb+g.o_tov))
    g['glen'] = g.tmp/5.0
    # +/- 합이 5×마진과 맞는 경기만 온·오프에 쓴다 (기록 오류 경기 제외)
    g['pm_ok'] = has_pm & ((g.spm - 5*(g.pts - g.opp_pts)).abs() <= 1)
    return g

# ---------------------------------------------------------------- 상대 수준
# 상대 팀 O를 만났을 때 기록이 얼마나 쉽게(어렵게) 나오는지 = O가 허용한(또는 O가 당한) 비율 ÷ 리그 비율.
# 선수의 팀 T와 O의 맞대결은 빼고 계산한다(자기 기록이 상대 기준에 섞이지 않도록).
OPP_DEF = {  # O의 수비가 허용한 것: 상대 팀(=선수 팀)의 공격 기록, O를 opp로 갖는 행에서
    'ts':  (lambda d: d.pts, lambda d: 2*(d.fga + 0.44*d.fta)),
    'tov': (lambda d: d.tov, lambda d: d.fga + 0.44*d.fta + d.tov),
    'ast': (lambda d: d.ast, lambda d: d.fgm),
    'orb': (lambda d: d.orb, lambda d: d.orb + d.o_drb),
}
OPP_OFF = {  # O의 공격이 당한 것: O 자신의 행에서
    'stl': (lambda d: d.o_stl, lambda d: d.poss),
    'blk': (lambda d: d.o_blk, lambda d: d.fga - d.tpa),
    'drb': (lambda d: d.o_drb, lambda d: d.o_drb + d.orb),
    'pf':  (lambda d: d.o_pf, lambda d: d.poss),   # O가 공격 포제션당 얻어낸 파울(= 상대가 범한 파울)
}
OPP_DEF['fd'] = (lambda d: d.o_pf, lambda d: d.poss)   # O의 수비가 포제션당 범한 파울(= 상대가 얻어낸 파울)
def opp_factors(g):
    """팀-경기 행(T가 O를 만난 경기)마다 상대 난이도 배율 f_k = 비율_k(O, T전 제외) / 리그 비율_k"""
    out = g[['game_id','team_abbreviation','opp']].copy()
    for k, (fn, fd) in list(OPP_DEF.items()) + list(OPP_OFF.items()):
        d = g.assign(_n=fn(g), _d=fd(g))
        lg = d._n.sum()/d._d.sum()
        if k in OPP_DEF:   # O = opp 열, 짝 = (opp, team)
            tot = d.groupby('opp')[['_n','_d']].sum(); pair = d.groupby(['opp','team_abbreviation'])[['_n','_d']].sum()
            key_o, key_t = out.opp, out.team_abbreviation
            tn = tot._n.reindex(key_o).values; td = tot._d.reindex(key_o).values
            pi = pd.MultiIndex.from_arrays([key_o, key_t])
        else:              # O = team 열, 짝 = (team, opp)
            tot = d.groupby('team_abbreviation')[['_n','_d']].sum(); pair = d.groupby(['team_abbreviation','opp'])[['_n','_d']].sum()
            key_o, key_t = out.opp, out.team_abbreviation
            tn = tot._n.reindex(key_o).values; td = tot._d.reindex(key_o).values
            pi = pd.MultiIndex.from_arrays([key_o, key_t])
        pn = pair._n.reindex(pi).fillna(0).values; pd_ = pair._d.reindex(pi).fillna(0).values
        out['f_'+k] = ((tn - pn)/(td - pd_))/lg
    return out

# ---------------------------------------------------------------- 집계
AGG = dict(
    name=('athlete_display_name','last'), team=('team_abbreviation','last'), pos=('athlete_position_abbreviation','last'),
    G=('game_id','nunique'), MP=('minutes','sum'), first=('game_date','min'), last=('game_date','max'),
    PTS=('points','sum'), REB=('rebounds','sum'), AST=('assists','sum'), STL=('steals','sum'), BLK=('blocks','sum'),
    TOV=('turnovers','sum'), FGM=('field_goals_made','sum'), FGA=('field_goals_attempted','sum'),
    TPM=('three_point_field_goals_made','sum'), TPA=('three_point_field_goals_attempted','sum'),
    FTM=('free_throws_made','sum'), FTA=('free_throws_attempted','sum'), ORB=('offensive_rebounds','sum'),
    DRB=('defensive_rebounds','sum'), PF=('fouls','sum'),
    **{f'W_{k}': (f'w_{k}', 'sum') for k in ['ts','tov','ast','orb','stl','blk','drb','pf','fd']},
    **{f'WF_{k}': (f'wf_{k}', 'sum') for k in ['ts','tov','ast','orb','stl','blk','drb','pf','fd']},
    FDNS=('fd_ns','sum'), FDOK=('fd_ok','max'),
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
    a['PF_P'] = 100*a.PF*(a.T_mp/5)/(a.MP*a.T_poss)   # 코트에 있는 동안 상대 포제션 100번당 파울
    a['rTS'] = a.TS - lg_ts
    a['PAR36'] = 36*(a.PTS - 2*(lg_ts-REP_TS)/100*tsa)/a.MP
    # 상대 수준 보정: 만난 상대들의 평균 난이도 배율 F_k로 나눈다 (F>1 = 기록이 쉽게 나오는 상대를 많이 만남)
    for k in ['ts','tov','ast','orb','stl','blk','drb','pf','fd']:
        a['F_'+k] = (a['WF_'+k]/a['W_'+k].replace(0, np.nan)).fillna(1.0)
    # 얻어낸 비슈팅 파울: 자유투로 이어진 일반·루즈볼·테이크 파울 등 (코트에 있는 동안 팀 포제션 100번당)
    a['FD_P'] = np.where(a.FDOK > 0, 100*a.FDNS*(a.T_mp/5)/(a.MP*a.T_poss), np.nan)
    a['PAR36_A'] = 36*(a.PTS - 2*(lg_ts*a.F_ts - REP_TS)/100*tsa)/a.MP
    a['AST_PA'] = a.AST_P/a.F_ast; a['TOV_PA'] = a.TOV_P/a.F_tov
    a['STL_PA'] = a.STL_P/a.F_stl; a['BLK_PA'] = a.BLK_P/a.F_blk
    a['DRB_PA'] = a.DRB_P/a.F_drb; a['ORB_PA'] = a.ORB_P/a.F_orb
    a['PF_PA'] = a.PF_P/a.F_pf
    a['FD_PA'] = a.FD_P/a.F_fd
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
    of = opp_factors(g)
    p = p.merge(of.drop(columns=['opp']), on=['game_id','team_abbreviation'], how='left')
    tsa_g = p.field_goals_attempted + 0.44*p.free_throws_attempted
    wts = {'ts': tsa_g, 'tov': tsa_g + p.turnovers, 'ast': p.minutes, 'orb': p.minutes, 'stl': p.minutes, 'blk': p.minutes, 'drb': p.minutes, 'pf': p.minutes, 'fd': p.minutes}
    attach_fd(p, y, 2)
    for k, wv in wts.items():
        p['w_'+k] = wv; p['wf_'+k] = wv*p['f_'+k].fillna(1.0)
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

    # ---- 보정 득실(RAPM): 플레이바이플레이 스틴트가 있고 품질 기준을 넘는 시즌만
    cut = g.date.sort_values().iloc[len(g)//2]
    rp = rapm_season(y, g, played, cut)
    has_rapm = rp is not None
    attach_rapm(full, stint, rp['full'] if has_rapm else None)
    halves = None
    if has_rapm and y not in IN_PROGRESS:
        h1, h2 = rates(agg(played[played.game_date < cut]), lg_ts), rates(agg(played[played.game_date >= cut]), lg_ts)
        attach_rapm(h1, None, rp['h1']); attach_rapm(h2, None, rp['h2'])
        halves = (h1, h2)
    team_games = int(g.groupby('team_abbreviation').game_id.nunique().median())
    min_mp = max(50, round(FULL_MIN_MP*team_games/82))
    return dict(y=y, full=full, stint=stint, halves=halves, lg_ts=lg_ts, g=g, team_games=team_games, has_pm=has_pm,
                has_rapm=has_rapm, rapm_info=(rp['info'] if has_rapm else None),
                min_mp=min_mp, cup=cup, pm_ok=float(g.pm_ok.mean()) if has_pm else 0.0)

def fd_counts(y, season_type):
    """(경기, 선수)별 얻어낸 비슈팅 파울 수. 자유투가 따라온 파울만 (fd_infer.py)"""
    f = f'{PBP}/play_by_play_{y}.parquet'
    if not os.path.exists(f): return None
    r = FI.infer(FI.load(PBP, y, season_type))
    r = r[(r.k == 'NS') & r.drawn_ft.notna()]
    return r.groupby(['game_id', 'drawn_ft']).size().rename('fd_ns').reset_index().rename(columns={'drawn_ft': 'aid'})

def attach_fd(p, y, season_type, ok=None):
    """플레이바이플레이 품질 기준을 넘긴 시즌만 파울 유도를 붙인다 (나머지 시즌은 범한 파울만으로 파울 득실 축)"""
    if ok is None:
        q = pbp_quality(y); ok = q is not None and q.get('min_within_1', 0) >= PBP_MIN_OK
    c = fd_counts(y, season_type) if ok else None
    p['fd_ok'] = 1 if c is not None else 0
    if c is None: p['fd_ns'] = 0.0; return
    key = p.game_id.astype(str) + '|' + p.athlete_id.apply(lambda v: '' if pd.isna(v) else str(int(float(v))))
    m = dict(zip(c.game_id.astype(str) + '|' + c.aid, c.fd_ns))
    p['fd_ns'] = key.map(m).fillna(0.0).values

def pbp_quality(y):
    if not STD: return None
    f = os.path.join(STD, f'check_{y}.json')
    return json.load(open(f)) if os.path.exists(f) else None

def rapm_season(y, g, played, cut):
    q = pbp_quality(y)
    if q is None or q.get('min_within_1', 0) < PBP_MIN_OK: return None
    st = RP.load_stints(os.path.join(STD, f'stints_{y}.npz'))
    gg = g.drop_duplicates('game_id')
    pace = dict(zip(gg.game_id.astype(str), gg.poss/(gg.glen*60)))
    bx = played[['game_id','athlete_id','team_abbreviation','game_date']].copy()
    bx['game_id'] = bx.game_id.astype(str); bx['athlete_id'] = bx.athlete_id.apply(lambda v: str(int(float(v))))
    F = RP.frame(st, bx, pace, set(g.loc[g.pm_ok.astype(bool), 'game_id'].astype(str)))
    out = {'info': {'stints': int(len(F)), 'poss': float(F.poss.sum()), 'games': int(F.g.nunique()),
                    'min_within_1': q.get('min_within_1'), 'pm_exact': q.get('pm_exact'), 'clean_share': q.get('game_clean_share')}}
    for nm, sub in (('full', F), ('h1', F[F.date < cut]), ('h2', F[F.date >= cut])):
        if len(sub) < 1000: out[nm] = None; continue
        b, c = RP.fit(sub, LAM)
        ex = RP.exposure(sub, b)
        out[nm] = {'b': b, 'c': c, 'ex': ex, 'on': RP.oncourt(sub)}
        if nm == 'full': out['info']['hca'] = round(c, 2)
    return out

def attach_rapm(full, stint, r):
    """(선수|팀) 단위 RAPM을 시즌 행(포제션 가중 평균)과 팀별 구간 행에 붙인다"""
    cols = ['RAPM','POSS','TMQ','OPQ']
    OC = ['ON_P','ON_PF','ON_PA','OFF_P','OFF_PF','OFF_PA']
    if r is None:
        for f in (full, stint):
            if f is not None:
                for c in cols + OC: f[c] = np.nan
                oncourt_rates(f)
        return
    on = pd.DataFrame([(k.split('|', 1)[0], k.split('|', 1)[1]) + v for k, v in r['on'].items()], columns=['aid','team'] + OC)
    rows = []
    for k, (poss, tmq, opq) in r['ex'].items():
        aid, team = k.split('|', 1)
        rows.append((aid, team, r['b'].get(k, 0.0), poss, tmq, opq))
    d = pd.DataFrame(rows, columns=['aid','team','RAPM','POSS','TMQ','OPQ'])
    if stint is not None:
        m = stint[['athlete_id','team_abbreviation']].assign(athlete_id=stint.athlete_id.apply(lambda v: str(int(float(v))))).merge(d, left_on=['athlete_id','team_abbreviation'], right_on=['aid','team'], how='left')
        for c in cols: stint[c] = m[c].values
        m2 = stint[['athlete_id','team_abbreviation']].assign(athlete_id=stint.athlete_id.apply(lambda v: str(int(float(v))))).merge(on, left_on=['athlete_id','team_abbreviation'], right_on=['aid','team'], how='left')
        for c in OC: stint[c] = m2[c].values
        oncourt_rates(stint)
    agg_ = d.assign(wR=d.RAPM*d.POSS, wT=d.TMQ*d.POSS, wO=d.OPQ*d.POSS).groupby('aid')[['POSS','wR','wT','wO']].sum()
    agg_['RAPM'] = agg_.wR/agg_.POSS; agg_['TMQ'] = agg_.wT/agg_.POSS; agg_['OPQ'] = agg_.wO/agg_.POSS
    m = full[['athlete_id']].assign(athlete_id=full.athlete_id.apply(lambda v: str(int(float(v))))).merge(agg_[cols].reset_index(), left_on='athlete_id', right_on='aid', how='left')
    for c in cols: full[c] = m[c].values
    oa = on.groupby('aid')[OC].sum()
    m2 = full[['athlete_id']].assign(athlete_id=full.athlete_id.apply(lambda v: str(int(float(v))))).merge(oa.reset_index(), left_on='athlete_id', right_on='aid', how='left')
    for c in OC: full[c] = m2[c].values
    oncourt_rates(full)

def oncourt_rates(f):
    """코트 위 레이팅: 그가 코트에 있을 때 팀의 100포제션당 득점(ORtg)·실점(DRtg)·득실(Net), 같은 경기 벤치일 때의 Net"""
    P = f.ON_P.where(f.ON_P > 0)
    f['ORTG_ON'] = 100*f.ON_PF/P; f['DRTG_ON'] = 100*f.ON_PA/P; f['NET_ON'] = f.ORTG_ON - f.DRTG_ON
    Q = f.OFF_P.where(f.OFF_P > 20)
    f['NET_OFF'] = 100*(f.OFF_PF - f.OFF_PA)/Q

# ---------------------------------------------------------------- 성분
BOX = ['shoot','play','defn','board','foul']
ADJ = os.environ.get('CII_ADJ', '1') == '1'   # 상대 수준 보정 켜기(기본)
def K_(k):
    m = {'PAR36':'PAR36_A','AST_P':'AST_PA','TOV_P':'TOV_PA','STL_P':'STL_PA','BLK_P':'BLK_PA','DRB_P':'DRB_PA','ORB_P':'ORB_PA','PF_P':'PF_PA','FD_P':'FD_PA'}
    return m.get(k, k) if ADJ else k
MINS = os.environ.get('CII_MINS', '1') == '1'   # 경기당 출전 시간 축 (exp_min.py)
NOREL = ['mins'] if MINS else []                 # 신뢰도 ρ(m)로 당기지 않는 축: 출전 시간은 경기 단위 비율 기록이 아님
def col_(a, k):
    return a.MP/a.G.where(a.G > 0) if k == 'MPG' else a[K_(k)]
def ref_stats(a, pool):
    keys = ['PAR36','AST_P','TOV_P','STL_P','BLK_P','DRB_P','ORB_P','PF_P','FD_P','RAPM','WW_S','MPG']
    return {k: (col_(a, k)[pool].mean(), col_(a, k)[pool].std()) for k in keys}

TEAM_WW = float(os.environ.get('CII_TEAM_WW', 0.0))   # 득실 영향 축 안에서 출전·결장 승률의 몫 (cv로 판단)
def components(a, R, has_team=True):
    Z = lambda k: (col_(a, k) - R[k][0])/R[k][1]
    c = pd.DataFrame(index=a.index)
    c['shoot'] = Z('PAR36')
    c['play'] = 0.7*Z('AST_P') - 0.3*Z('TOV_P')
    c['defn'] = (Z('STL_P') + Z('BLK_P') + Z('DRB_P'))/3
    c['board'] = Z('ORB_P')
    # 파울 득실: 범한 파울은 적을수록 +, 얻어낸 비슈팅 파울은 많을수록 + (파울 유도를 잴 수 없는 시즌은 범한 파울만)
    zfd = Z('FD_P')
    c['foul'] = np.where(zfd.notna(), FOUL_W[0]*(-Z('PF_P')) + FOUL_W[1]*zfd.fillna(0), -Z('PF_P'))
    c['mins'] = Z('MPG')
    if has_team:
        c['team'] = (1 - TEAM_WW)*Z('RAPM') + (TEAM_WW*Z('WW_S') if TEAM_WW else 0.0)
    else:
        c['team'] = 0.0
    return c.fillna(0)

FEATS = BOX + NOREL + ['prior']
def design(h1, h2, mn=300):
    """전반기 기록(상대 보정 박스 네 축 + 전반기 RAPM) → 후반기 RAPM(표준화)"""
    pool = h1.MP >= mn
    R = ref_stats(h1.assign(WW_S=0.0), pool)
    c = components(h1.assign(WW_S=0.0), R)[BOX + NOREL]
    c['prior'] = (h1.RAPM - R['RAPM'][0])/R['RAPM'][1]
    m = h1[['athlete_id','MP','ONOFF_S']].join(c).merge(h2[['athlete_id','RAPM','MP']], on='athlete_id', suffixes=('1','2'))
    m = m[(m.MP1 >= mn) & (m.MP2 >= mn)].dropna(subset=['prior','RAPM'])
    t = (m.RAPM - m.RAPM.mean())/m.RAPM.std()
    return m[FEATS].values, t.values, m

def ridge(X, y, lam=5.0):
    return np.linalg.solve(X.T@X + lam*np.eye(X.shape[1]), X.T@y)

def r1(v, n=1):
    try:
        if v is None or pd.isna(v) or not np.isfinite(v): return None
    except TypeError:
        return None
    return round(float(v), n)

def load_seasons(only=None):
    import pickle
    cache = os.environ.get('CII_CACHE')
    S = {}
    for y in (only or YEARS):
        tag = f"{cache}_{y}_lam{int(LAM)}_adj{int(ADJ)}.pkl" if cache else None
        if tag and os.path.exists(tag):
            S[y] = pickle.load(open(tag, 'rb')); continue
        S[y] = season(y)
        print('season', y, 'rapm', S[y]['has_rapm'], S[y]['rapm_info'], flush=True)
        if tag: pickle.dump(S[y], open(tag, 'wb'))
    return S

def gt_test():
    """가비지 타임·클러치 검토 결과 (exp_gt.py). 선수별 시즌 목록은 빼고 요약만"""
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exp_gt.json')
    if not os.path.exists(f): return None
    d = json.load(open(f)); d.pop('by_season', None)
    return d

FROZEN = os.environ.get('CII_FROZEN_META')   # 진행 중 시즌만 갱신: 가중치·환산식을 이 meta.json 값으로 고정하고 CII_YEARS 시즌만 계산
RUN_YEARS = [int(v) for v in os.environ['CII_YEARS'].split(',')] if os.environ.get('CII_YEARS') else YEARS

def main():
    os.makedirs(OUTD, exist_ok=True)
    S = load_seasons(RUN_YEARS if FROZEN else None)
    for y in RUN_YEARS:
        s = S[y]
        print(y, 'games', s['g'].game_id.nunique(), 'pm', s['has_pm'], 'rapm', s['has_rapm'], s['rapm_info'], 'min_mp', s['min_mp'], flush=True)
    if FROZEN:
        W = json.load(open(FROZEN))['weights']; train = []
    else:
      train = [y for y in YEARS if S[y]['halves'] is not None]
      D = {y: design(*S[y]['halves']) for y in train}
      # 한 시즌씩 빼고 학습 → 빠진 시즌에 시험
      cv, cv_box, cv_prior, ppg, cv_onoff = [], [], [], [], []
      for te in train:
          X = np.vstack([D[y][0] for y in train if y != te]); T = np.concatenate([D[y][1] for y in train if y != te])
          b = ridge(X, T); Xt, Tt, mt = D[te]
          cv.append(np.corrcoef(Xt@b, Tt)[0,1])
          nb = len(BOX); bb = ridge(X[:, :nb], T); cv_box.append(np.corrcoef(Xt[:, :nb]@bb, Tt)[0,1])
          cv_prior.append(np.corrcoef(Xt[:, -1], Tt)[0,1])
          ok = mt.ONOFF_S.notna().values
          if ok.sum() > 50 and S[te]['has_pm']: cv_onoff.append(np.corrcoef(mt.ONOFF_S.values[ok], Tt[ok])[0,1])
      for y in train:
          h1, h2 = S[y]['halves']
          m = h1[['athlete_id','MP','PTS','G']].merge(h2[['athlete_id','RAPM','MP']], on='athlete_id', suffixes=('1','2'))
          m = m[(m.MP1 >= 300) & (m.MP2 >= 300)].dropna(subset=['RAPM'])
          ppg.append(np.corrcoef(m.PTS/m.G, m.RAPM)[0,1])
      X = np.vstack([D[y][0] for y in train]); T = np.concatenate([D[y][1] for y in train])
      beta = ridge(X, T); raw_w = dict(zip(FEATS, beta))
      w = {k: max(0.0, raw_w[k]) for k in BOX + NOREL}; w['team'] = max(0.0, raw_w['prior'])
      tot = sum(w.values()); W = {k: round(v/tot, 3) for k, v in w.items()}
      print('weights', W, 'raw', {k: round(v, 3) for k, v in raw_w.items()}, 'cv', np.mean(cv), np.mean(cv_box), np.mean(cv_prior), np.mean(ppg), flush=True)

    # 1단계: 시즌별 성분과 지수
    tw_all = sum(W.values()); tw_box = sum(W[k] for k in BOX + NOREL)
    prep = {}
    for y in RUN_YEARS:
        s = S[y]; a = s['full']; st = s['stint']; ht = s['has_rapm']
        q = a.MP >= s['min_mp']
        R = ref_stats(a, q)
        c = components(a, R, ht); cs = components(st, R, ht)
        rel = a.MP/(a.MP + K_REL); rels = st.MP/(st.MP + K_REL)
        def sc(cc, rr, team_on):
            boxsum = rr*sum(W[k]*cc[k] for k in BOX) + sum(W[k]*cc[k] for k in NOREL)
            return (boxsum + W['team']*cc['team'])/tw_all if team_on else boxsum/tw_box
        score = sc(c, rel, ht); sscore = sc(cs, rels, ht)
        score_box = sc(c, rel, False)
        # 코트 위 포제션: 스틴트가 있으면 그 값, 없으면 출전 분 × 그가 뛴 경기의 48분당 포제션
        est = lambda f: f.MP*f.T_poss/(f.T_mp/5)
        a['POSS_E'] = a.POSS.where(a.POSS.notna(), est(a)); st['POSS_E'] = st.POSS.where(st.POSS.notna(), est(st))
        prep[y] = dict(q=q, c=c, cs=cs, rel=rel, rels=rels, score=score, sscore=sscore, score_box=score_box)
    # 2단계: 지수 → 100포제션당 득실로 환산 (RAPM 시즌의 기준 통과 선수, 시즌 합쳐 회귀)
    if FROZEN:
        cal = json.load(open(FROZEN))['calib']
    else:
        xs, xb, ys = [], [], []
        for y in RUN_YEARS:
            if not S[y]['has_rapm']: continue
            a = S[y]['full']; p = prep[y]; q = p['q'] & a.RAPM.notna()
            xs.append(p['score'][q].values); xb.append(p['score_box'][q].values); ys.append(a.RAPM[q].values)
        xs, xb, ys = np.concatenate(xs), np.concatenate(xb), np.concatenate(ys)
        # 박스 네 축 합성(ρ 미적용)과 RAPM이 얼마나 겹치나: 시즌별 상관의 평균
        rbt = []
        for y in RUN_YEARS:
            if not S[y]['has_rapm'] or y in IN_PROGRESS: continue
            a = S[y]['full']; p = prep[y]; q = p['q'] & a.RAPM.notna()
            bz = sum(W[k]*p['c'][k] for k in BOX + NOREL)/tw_box
            rbt.append(np.corrcoef(bz[q], a.RAPM[q])[0,1])
        cal = {'team': [float(v) for v in np.polyfit(xs, ys, 1)[::-1]], 'box': [float(v) for v in np.polyfit(xb, ys, 1)[::-1]],
               'r_team': round(float(np.corrcoef(xs, ys)[0,1]), 3), 'r_box': round(float(np.corrcoef(xb, ys)[0,1]), 3),
               'r_box_vs_rapm': round(float(np.mean(rbt)), 3), 'r_box_vs_rapm_range': [round(float(np.min(rbt)), 3), round(float(np.max(rbt)), 3)]}
        if os.environ.get('CII_CALIB_FROM'):   # 진행 중 시즌만 새로 계산할 때: 환산식을 기존 값으로 고정해 다른 시즌 숫자가 바뀌지 않게 한다
            cal = json.load(open(os.environ['CII_CALIB_FROM']))['calib']
    print('calibration', cal, flush=True)

    seasons_meta, scores_by_year, rapm_by_year = [], {}, {}
    for y in RUN_YEARS:
        s = S[y]; a = s['full']; st = s['stint']; p = prep[y]; q = p['q']; ht = s['has_rapm']
        c, cs, rel, rels, score = p['c'], p['cs'], p['rel'], p['rels'], p['score']
        ca, cb = cal['team'] if ht else cal['box']
        if ht:
            # 동료·상대 수준은 리그 평균 라인업 대비로 (출전이 많은 선수일수록 RAPM이 커서 평균이 0이 아님)
            w_ = a.POSS.fillna(0)
            for c_ in ('TMQ', 'OPQ'):
                mu = float((a[c_].fillna(0)*w_).sum()/w_.sum())
                a[c_] = a[c_] - mu; st[c_] = st[c_] - mu
                s.setdefault('qmean', {})[c_] = round(mu, 2)
        a['IMP'] = ca + cb*score; a['CUM'] = a.IMP*a.POSS_E/100
        st['IMP'] = ca + cb*p['sscore']; st['CUM'] = st.IMP*st.POSS_E/100
        scores_by_year[y] = dict(zip(a.athlete_id.astype(int).astype(str), score.where(q)))
        rapm_by_year[y] = dict(zip(a.athlete_id.astype(int).astype(str), a.RAPM.where(q))) if ht else {}
        def base(r, z, relv):
            return [r1(r.G, 0), int(round(r.MP)), r1(r.MP/r.G), r1(r.PTS/r.G), r1(r.REB/r.G), r1(r.AST/r.G), r1(r.STL/r.G),
                    r1(r.BLK/r.G), r1(r.TOV/r.G),
                    r1(100*r.FGM/r.FGA) if r.FGA else None, r1(100*r.TPM/r.TPA) if r.TPA else None,
                    r1(100*r.FTM/r.FTA) if r.FTA else None, r1(r.TPA/r.G), r1(r.FTA/r.G),
                    r1(r.TS), r1(r.EFG), r1(r.USG), r1(r.AST_P), r1(r.TOV_P), r1(r.ASTTO, 2), r1(r.STL_P), r1(r.BLK_P),
                    r1(r.DRB_P), r1(r.ORB_P), r1(r.PAR36, 2),
                    r1(r.ON48) if s['has_pm'] else None, r1(r.OFF48) if s['has_pm'] else None,
                    r1(r.ONOFF) if s['has_pm'] else None, r1(r.ONOFF_S) if s['has_pm'] else None,
                    int(r.gp), int(r.wp), int(r.gm), int(r.wm), r1(100*r.WW_S), round(float(relv), 3)] + \
                   [round(float(z[k]), 3) for k in ['shoot','play','defn','board','team','foul']] + \
                   [r1(r.PAR36_A, 2), r1(r.AST_PA), r1(r.TOV_PA), r1(r.STL_PA), r1(r.BLK_PA), r1(r.DRB_PA), r1(r.ORB_PA),
                    r1(r.RAPM, 2) if ht else None, int(round(r.POSS_E)) if pd.notna(r.POSS_E) else None,
                    r1(r.TMQ, 2) if ht else None, r1(r.OPQ, 2) if ht else None, r1(r.IMP, 2), r1(r.CUM, 1),
                    r1(r.F_ts, 3), r1(r.F_tov, 3), r1(r.F_ast, 3), r1(r.F_stl, 3), r1(r.F_blk, 3), r1(r.F_drb, 3), r1(r.F_orb, 3),
                    r1(r.FGA/r.G), r1(r.PF/r.G), r1(r.PF_P, 2), r1(r.PF_PA, 2), r1(r.F_pf, 3),
                    r1(r.ORTG_ON) if ht else None, r1(r.DRTG_ON) if ht else None, r1(r.NET_ON) if ht else None, r1(r.NET_OFF) if ht else None,
                    r1(r.FD_P, 2), r1(r.FD_PA, 2), round(float(z['mins']), 3)]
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
        meta = {'y': y, 'label': label(y), 'has_pm': s['has_pm'], 'has_rapm': ht, 'rapm': s['rapm_info'], 'in_progress': y in IN_PROGRESS,
                'lg_ts': round(float(s['lg_ts']), 2), 'games': int(g.game_id.nunique()),
                'first': str(g.date.min().date()), 'last': str(g.date.max().date()), 'team_games': s['team_games'],
                'min_mp': int(s['min_mp']), 'n_qual': int(q.sum()), 'n_all': int(len(a)),
                'n_traded': len(stints), 'pm_ok': round(s['pm_ok'], 3), 'cup_excluded': s['cup'] is not None, 'qmean': s.get('qmean'),
                'has_fd': bool(a.FDOK.max() > 0),
                'opp_sd': {k: round(float(a.loc[q, 'F_'+k].std()), 4) for k in ['ts','tov','ast','stl','blk','drb','orb','pf','fd']}}
        with open(f"{OUTD}/s{y}.json", 'w') as fh:
            json.dump({'meta': meta, 'rows': rows, 'stints': stints}, fh, ensure_ascii=False, separators=(',', ':'))
        seasons_meta.append(meta)

    if FROZEN:   # 고정 모드: 계산한 시즌의 meta 항목만 바꿔 meta.json을 다시 쓴다
        fm = json.load(open(FROZEN)); new = {m['y']: m for m in seasons_meta}
        fm['seasons'] = [new.get(m['y'], m) for m in fm['seasons']]
        with open(f"{OUTD}/meta.json", 'w') as fh: json.dump(fm, fh, ensure_ascii=False, separators=(',', ':'))
        return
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
    rp_years = [y for y in YEARS if S[y]['has_rapm']]
    def restrict(fn, years):
        return lambda y: fn(y) if (y in years) else {}
    stab = {
        'score': pair_r(restrict(lambda y: scores_by_year[y], rp_years), restrict(lambda y: scores_by_year[y], rp_years)),
        'score_all': pair_r(lambda y: scores_by_year[y], lambda y: scores_by_year[y]),
        'PTS': pair_r(lambda y: col(y, 'PPG'), lambda y: col(y, 'PPG')),
        'ONOFF': pair_r(restrict(lambda y: col(y, 'ONOFF'), pm_years), restrict(lambda y: col(y, 'ONOFF'), pm_years)),
        'RAPM': pair_r(restrict(lambda y: rapm_by_year[y], rp_years), restrict(lambda y: rapm_by_year[y], rp_years)),
        'WW': pair_r(lambda y: col(y, 'WWD'), lambda y: col(y, 'WWD')),
    }
    print('stability', stab, flush=True)
    meta = {'version': 3, 'weights': W, 'raw_beta': {k: round(float(v), 3) for k, v in raw_w.items()},
            'cv': {'full': round(float(np.mean(cv)), 3), 'box': round(float(np.mean(cv_box)), 3),
                   'prior': round(float(np.mean(cv_prior)), 3), 'ppg': round(float(np.mean(ppg)), 3),
                   'onoff': round(float(np.mean(cv_onoff)), 3) if cv_onoff else None,
                   'full_min': round(float(np.min(cv)), 3), 'full_max': round(float(np.max(cv)), 3),
                   'n_seasons': len(train), 'n_obs': int(len(T)), 'train': [label(y) for y in train]},
            'calib': cal,
            'stability': stab, 'params': {'LAM': LAM, 'WW_VAR': WW_VAR, 'K_REL': K_REL, 'REP_TS': REP_TS, 'MIN_MP': FULL_MIN_MP, 'FOUL_W': list(FOUL_W), 'MINS': MINS,
                                          'PBP_MIN_OK': PBP_MIN_OK, 'TEAM_WW': TEAM_WW, 'ADJ': ADJ},
            'kfit': json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kfit3.json'))) if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kfit3.json')) else None,
            'lam_cv': json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lam_cv.json'))) if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lam_cv.json')) else None,
            'oncourt_test': dict(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exp_oncourt.json'))), move=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exp_oncourt_move.json')))) if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exp_oncourt_move.json')) else None,
            'axes_test': json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exp_axes.json'))) if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exp_axes.json')) else None,
            'pf_test': json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exp_pf.json'))) if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exp_pf.json')) else None,
            'fd_test': json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exp_fd.json'))) if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exp_fd.json')) else None,
            'fd2_test': json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exp_fd2.json'))) if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exp_fd2.json')) else None,
            'ww_test': json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exp_ww.json'))) if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exp_ww.json')) else None,
            'gt_test': gt_test(),
            'seasons': seasons_meta}
    with open(f"{OUTD}/meta.json", 'w') as fh: json.dump(meta, fh, ensure_ascii=False, separators=(',', ':'))

if __name__ == '__main__':
    if os.environ.get('CII_ONLY'):
        load_seasons([int(v) for v in os.environ['CII_ONLY'].split(',')])
    else:
        main()
