"""플레이바이플레이에서 '스틴트'(10명이 바뀌지 않고 뛴 구간)를 만든다.
사용: python3 -I stints.py <work_dir> <pbp_dir> <rawall_dir> <out_dir> <year> [<year> ...]
출력: <out_dir>/stints_<y>.npz  (홈5, 원정5, 길이(초), 홈 득점, 원정 득점, 게임ID)
      <out_dir>/check_<y>.json (박스스코어 출전 시간·+/−와의 대조 결과)
"""
import json, os, re, sys
import numpy as np
import pandas as pd

WORK, PBP, RAW, OUT = sys.argv[1:5]
YEARS = [int(v) for v in sys.argv[5:] if v != 'nosublast']
SUBS_LAST = 'nosublast' not in sys.argv
sys.path.insert(0, WORK)
src = open(os.path.join(WORK, 'build2.py')).read().split("# ---------------------------------------------------------------- 집계")[0]
src = src.replace("RAW, OUTD = sys.argv[1], sys.argv[2]", f"RAW = {RAW!r}")
ns = {}
exec(src, ns)
load = ns['load']

SKIP = re.compile(r'Technical|Ejection|Timeout|Delay|Coach|Flagrant Foul Type|Defensive 3-Seconds Technical', re.I)

def clock_s(r):
    try:
        return float(r.clock_minutes) * 60 + float(r.clock_seconds)
    except Exception:
        return np.nan

def period_len(p):
    return 720.0 if p <= 4 else 300.0

def period_start(p):
    return 720.0 * min(p - 1, 4) + 300.0 * max(p - 5, 0)

def build(y):
    box, cup = load(y)
    box = box[box.minutes > 0].copy()
    box = box[box.athlete_id.notna()].copy()
    box['athlete_id'] = box.athlete_id.apply(lambda v: str(int(float(v))))
    box['team_id'] = box.team_id.apply(lambda v: str(int(float(v))))
    gids = set(box.game_id.unique())
    p = pd.read_parquet(f"{PBP}/play_by_play_{y}.parquet")
    p['game_id'] = p.game_id.astype(str)
    p = p[p.game_id.isin(gids)].copy()
    for c in ['athlete_id_1', 'athlete_id_2', 'athlete_id_3', 'team_id', 'home_team_id', 'away_team_id']:
        p[c] = p[c].apply(lambda v: None if pd.isna(v) else str(int(float(v))))
    p['game_play_number'] = pd.to_numeric(p.game_play_number, errors='coerce')
    p = p.sort_values(['game_id', 'game_play_number'])
    p['cs'] = pd.to_numeric(p.clock_minutes, errors='coerce') * 60 + pd.to_numeric(p.clock_seconds, errors='coerce')
    p['home_score'] = pd.to_numeric(p.home_score, errors='coerce')
    p['away_score'] = pd.to_numeric(p.away_score, errors='coerce')
    p['period_number'] = pd.to_numeric(p.period_number, errors='coerce').astype(int)

    bteam = {(r.game_id, r.athlete_id): r.team_id for r in box[['game_id', 'athlete_id', 'team_id']].itertuples()}
    starters = box[box.starter.astype(bool)].groupby(['game_id', 'team_id']).athlete_id.apply(list).to_dict()
    roster = box.groupby(['game_id', 'team_id']).athlete_id.apply(list).to_dict()
    bmin = box.groupby(['game_id', 'team_id']).apply(lambda d: dict(zip(d.athlete_id, d.minutes))).to_dict()

    H, A, DUR, HP, AP, GID = [], [], [], [], [], []
    on_sec, on_pm = {}, {}
    stat = dict(games=0, games_ok=0, bad_period=0, sub_miss=0, fill_used=0, over5=0)
    for gid, ev in p.groupby('game_id', sort=False):
        hid, aid = ev.home_team_id.iloc[0], ev.away_team_id.iloc[0]
        if (gid, hid) not in roster or (gid, aid) not in roster:
            continue
        stat['games'] += 1
        prev_end = {hid: list(starters.get((gid, hid), [])), aid: list(starters.get((gid, aid), []))}
        game_bad = False
        hs0 = as0 = 0.0
        for per, pe in ev.groupby('period_number', sort=True):
            # 쿼터 시작 다섯 명 추론
            lineup = {}
            for t in (hid, aid):
                if per == 1 and len(starters.get((gid, t), [])) == 5:
                    lineup[t] = set(starters[(gid, t)]); continue
                first = {}
                for r in pe.itertuples():
                    if r.type_text == 'Substitution':
                        a_in, a_out = r.athlete_id_1, r.athlete_id_2
                        if a_in and bteam.get((gid, a_in)) == t and a_in not in first: first[a_in] = 'in'
                        if a_out and bteam.get((gid, a_out)) == t and a_out not in first: first[a_out] = 'on'
                    elif not SKIP.search(str(r.type_text)):
                        for a in (r.athlete_id_1, r.athlete_id_2, r.athlete_id_3):
                            if a and bteam.get((gid, a)) == t and a not in first: first[a] = 'on'
                s = [a for a, v in first.items() if v == 'on']
                if len(s) < 5:
                    for a in prev_end.get(t, []):
                        if len(s) >= 5: break
                        if a not in s and first.get(a) != 'in':
                            s.append(a); stat['fill_used'] += 1
                if len(s) < 5:
                    mins = bmin.get((gid, t), {})
                    for a in sorted(mins, key=lambda k: -mins[k]):
                        if len(s) >= 5: break
                        if a not in s and first.get(a) != 'in':
                            s.append(a); stat['fill_used'] += 1
                if len(s) > 5:
                    stat['over5'] += 1; game_bad = True
                lineup[t] = set(s[:5]) if len(s) > 5 else set(s)
            t0 = period_start(per); plen = period_len(per)
            seg_start = t0
            seg_h, seg_a = pe.home_score.iloc[0], pe.away_score.iloc[0]
            # 쿼터 첫 기록 이전 득점은 없다고 보고, 이전 쿼터 끝 점수에서 시작
            seg_h, seg_a = hs0, as0
            cur_h, cur_a = hs0, as0

            def close(t_end, hsc, asc):
                nonlocal seg_start, seg_h, seg_a
                d = t_end - seg_start
                if d > 0 or hsc != seg_h or asc != seg_a:
                    hl, al = sorted(lineup[hid]), sorted(lineup[aid])
                    H.append(hl); A.append(al); DUR.append(max(d, 0.0)); HP.append(hsc - seg_h); AP.append(asc - seg_a); GID.append(gid)
                    for pl in hl:
                        on_sec[(gid, pl)] = on_sec.get((gid, pl), 0) + max(d, 0); on_pm[(gid, pl)] = on_pm.get((gid, pl), 0) + (hsc - seg_h) - (asc - seg_a)
                    for pl in al:
                        on_sec[(gid, pl)] = on_sec.get((gid, pl), 0) + max(d, 0); on_pm[(gid, pl)] = on_pm.get((gid, pl), 0) + (asc - seg_a) - (hsc - seg_h)
                seg_start = t_end; seg_h, seg_a = hsc, asc

            # 같은 시각의 기록은 득점을 먼저, 교체를 나중에 처리한다 (자유투 도중 교체는 파울 당시 다섯 명의 기록)
            if SUBS_LAST:
                pe = pe.assign(_sub=(pe.type_text == 'Substitution').astype(int), _ord=np.arange(len(pe)))
                pe = pe.sort_values(['cs', '_sub', '_ord'], ascending=[False, True, True])
            for r in pe.itertuples():
                if r.type_text != 'Substitution':
                    if not np.isnan(r.home_score): cur_h = max(cur_h, r.home_score)
                    if not np.isnan(r.away_score): cur_a = max(cur_a, r.away_score)
                if r.type_text == 'Substitution':
                    t = bteam.get((gid, r.athlete_id_1)) or bteam.get((gid, r.athlete_id_2))
                    if t not in lineup: continue
                    tnow = t0 + plen - (r.cs if not np.isnan(r.cs) else plen)
                    # 교체 직전까지(같은 순간 앞선 기록 포함)의 점수로 구간을 닫는다
                    close(tnow, cur_h, cur_a)
                    if r.athlete_id_2 in lineup[t]: lineup[t].discard(r.athlete_id_2)
                    else: stat['sub_miss'] += 1
                    if r.athlete_id_1: lineup[t].add(r.athlete_id_1)
            close(t0 + plen, cur_h, cur_a)
            hs0, as0 = cur_h, cur_a
            prev_end = {t: list(lineup[t]) for t in lineup}
            if len(lineup[hid]) != 5 or len(lineup[aid]) != 5:
                stat['bad_period'] += 1; game_bad = True
        if not game_bad: stat['games_ok'] += 1

    # 박스스코어와 대조
    b = box[['game_id', 'athlete_id', 'minutes', 'pm']].copy()
    b['sec'] = [on_sec.get((g, a), 0.0) for g, a in zip(b.game_id, b.athlete_id)]
    b['spm'] = [on_pm.get((g, a), 0.0) for g, a in zip(b.game_id, b.athlete_id)]
    dmin = (b.sec / 60 - b.minutes).abs()
    chk = dict(stat, player_games=int(len(b)),
               min_within_1=float((dmin <= 1.0).mean()), min_within_3=float((dmin <= 3.0).mean()),
               mean_abs_min_err=float(dmin.mean()))
    if b.pm.notna().mean() > 0.5:
        bb = b[b.pm.notna()]
        chk.update(pm_exact=float((bb.spm == bb.pm).mean()), pm_within_2=float(((bb.spm - bb.pm).abs() <= 2).mean()),
                   pm_corr=float(np.corrcoef(bb.spm, bb.pm)[0, 1]))
    # 경기 단위 품질: 박스와 출전 시간·+/−가 모두 맞는 경기 비율
    b['ok'] = (dmin <= 1.5) & ((b.pm.isna()) | ((b.spm - b.pm).abs() <= 1))
    b['mok'] = (dmin <= 1.5)
    gok = b.groupby('game_id').ok.all()
    gmok = b.groupby('game_id').mok.all()
    chk['game_clean_share'] = float(gok.mean())
    np.savez_compressed(f"{OUT}/stints_{y}.npz", H=np.array(H, dtype=object), A=np.array(A, dtype=object),
                        D=np.array(DUR), HP=np.array(HP), AP=np.array(AP), G=np.array(GID), clean=np.array([gok.get(g, False) for g in GID]),
                        minok=np.array([gmok.get(g, False) for g in GID]))
    with open(f"{OUT}/check_{y}.json", 'w') as fh: json.dump(chk, fh)
    print(y, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in chk.items()}), flush=True)

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for y in YEARS: build(y)
