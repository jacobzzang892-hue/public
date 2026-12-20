"""진행 중인 시즌의 코트 영향력 지수만 다시 계산해 사이트 파일을 갱신한다 (GitHub Actions가 매일 실행).

사용: python -I pipeline/update_current.py <시즌 끝 연도, 예: 2027> [<사이트 폴더, 기본 .>]

하는 일
  1) sportsdataverse 릴리스에서 그 시즌 박스스코어·플레이바이플레이 파일을 새로 받는다
  2) 플레이바이플레이로 코트 위 10명 구간(스틴트)을 복원한다 (stints.py)
  3) build3.py 고정 모드: 가중치·환산식·신뢰도 상수 K·파울 비율·λ는 data/meta.json 값 그대로 두고 이 시즌만 계산한다
  4) 가비지 타임·클러치 참고값을 붙인다 (ctx_add.py와 같은 계산)
  5) data/s<연도>.json, data/meta.json의 그 시즌 항목, index.html 안에 들어 있는 META를 바꾼다
다른 시즌 파일과 가중치는 건드리지 않는다. 새 자료의 경기 수가 지금보다 적거나 득실 계산이 안 되면 아무것도 바꾸지 않는다.
"""
import json, os, shutil, subprocess, sys, tempfile, urllib.request

PIPE = os.path.dirname(os.path.abspath(__file__))
REL = 'https://github.com/sportsdataverse/sportsdataverse-data/releases/download'


def env_for(meta_path, work, y):
    P = json.load(open(meta_path))['params']
    e = dict(os.environ)
    e.update(CII_KREL=str(P['K_REL']), CII_LAM=str(P['LAM']), CII_FW_PF=str(P['FOUL_W'][0]), CII_FW_FD=str(P['FOUL_W'][1]),
             CII_FROZEN_META=meta_path, CII_YEARS=str(y), CII_IN_PROGRESS=str(y),
             CII_CACHE=os.path.join(work, 'cache', 'v'), CII_PBP=os.path.join(work, 'pbp'))
    return e


# ---------------------------------------------------------------- 가비지 타임·클러치 (ctx_add.py와 같은 식)
def flags(st, starters):
    import numpy as np, pandas as pd
    G = st['G'].astype(str); D = st['D']
    df = pd.DataFrame({'g': G, 'D': D, 'm': st['HP'] - st['AP']})
    t1 = df.groupby('g').D.cumsum().values; t0 = t1 - D
    m0 = (df.groupby('g').m.cumsum() - df.m).values
    q4 = (t0 >= 2160) & (t0 < 2880)
    left = 2880 - t0
    thr = np.where(left > 540, 25, np.where(left > 360, 20, 10))
    nst = np.array([sum(a in starters.get(g, ()) for a in h) + sum(a in starters.get(g, ()) for a in a_) for g, h, a_ in zip(G, st['H'], st['A'])])
    cond = q4 & (np.abs(m0) >= thr) & (nst <= 2)
    gt = np.zeros(len(G), bool); n = len(G); i = n - 1
    while i >= 0:
        j = i; g_ = G[i]
        while j >= 0 and G[j] == g_: j -= 1
        k = i
        while k > j and cond[k]: gt[k] = True; k -= 1
        i = j
    cl = (((t0 >= 2580) & (t0 < 2880)) | (t0 >= 2880)) & (np.abs(m0) <= 5)
    return gt, cl


def ctx(st, played, g):
    import numpy as np
    aid_s = lambda v: str(int(float(v)))
    pl = played.copy(); pl['aid'] = pl.athlete_id.map(aid_s); pl['game_id'] = pl.game_id.astype(str)
    starters = {str(k): v for k, v in pl[pl.starter.astype(bool)].groupby('game_id').aid.apply(set).items()}
    gt, cl = flags(st, starters)
    gg = g.drop_duplicates('game_id'); pace = dict(zip(gg.game_id.astype(str), gg.poss/(gg.glen*60)))
    G = st['G'].astype(str); keep = (st['D'] > 0) & st['clean'].astype(bool)
    acc = {}; tot = [0.0, 0.0, 0.0]
    for i in np.where(keep)[0]:
        ps = pace.get(G[i])
        if ps is None or not np.isfinite(ps): continue
        w = st['D'][i]*ps
        if w <= 0 or len(st['H'][i]) != 5 or len(st['A'][i]) != 5: continue
        tot[0] += w; tot[1] += w*gt[i]; tot[2] += w*cl[i]
        for keys, pf, pa in ((st['H'][i], st['HP'][i], st['AP'][i]), (st['A'][i], st['AP'][i], st['HP'][i])):
            for a in keys:
                e = acc.setdefault(a, [0.0, 0.0, 0.0, 0.0, 0.0]); e[0] += w
                if gt[i]: e[1] += w
                if cl[i]: e[2] += w; e[3] += pf; e[4] += pa
    out = {a: [round(100*e[1]/e[0], 1), int(round(e[2])), (round(100*(e[3] - e[4])/e[2], 1) if e[2] >= 1 else None)] for a, e in acc.items()}
    return out, {'gt_share': round(100*tot[1]/tot[0], 2), 'cl_share': round(100*tot[2]/tot[0], 2)}


def run_ctx(y, work, outd):
    """환경 변수(CII_*)가 build3 고정 모드와 같은 상태에서 따로 실행된다 (build3가 가져올 때 환경 변수를 읽기 때문)."""
    sys.argv = ['x', os.path.join(work, 'rawall'), outd, os.path.join(work, 'stints')]
    sys.path.insert(0, PIPE)
    import build3 as B
    import rapm as RP
    s = B.load_seasons([y])[y]
    if not s['has_rapm']: return
    p, _ = B.load(y)
    st = RP.load_stints(os.path.join(work, 'stints', f'stints_{y}.npz'))
    c, info = ctx(st, p[p.minutes > 0], s['g'])
    f = os.path.join(outd, f's{y}.json')
    d = json.load(open(f)); ids = {r[0] for r in d['rows']}
    d['ctx'] = {a: v for a, v in c.items() if a in ids}; d['meta']['ctx'] = info
    json.dump(d, open(f, 'w'), ensure_ascii=False, separators=(',', ':'))


# ---------------------------------------------------------------- 사이트 파일 바꾸기
def replace_meta_in_html(html, meta_text):
    key = 'const META = '
    i = html.index(key) + len(key)
    _, end = json.JSONDecoder().raw_decode(html, i)
    return html[:i] + meta_text + html[end:]


def main():
    y = int(sys.argv[1]); site = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else '.')
    data = os.path.join(site, 'data'); meta_path = os.path.join(data, 'meta.json')
    work = tempfile.mkdtemp(prefix='cii_')
    for sub in ('rawall', 'pbp', 'stints', 'out', 'cache'): os.makedirs(os.path.join(work, sub))
    # 1) 내려받기
    for tag, name, sub in (('espn_nba_player_boxscores', f'player_box_{y}.parquet', 'rawall'), ('espn_nba_pbp', f'play_by_play_{y}.parquet', 'pbp')):
        urllib.request.urlretrieve(f'{REL}/{tag}/{name}', os.path.join(work, sub, name))
        print('받음', name, os.path.getsize(os.path.join(work, sub, name)), 'bytes', flush=True)
    env = env_for(meta_path, work, y)
    # 2) 스틴트
    subprocess.run([sys.executable, '-I', os.path.join(PIPE, 'stints.py'), PIPE, os.path.join(work, 'pbp'), os.path.join(work, 'rawall'),
                    os.path.join(work, 'stints'), str(y)], check=True, env=env)
    # 3) 지수 (고정 모드)
    outd = os.path.join(work, 'out')
    subprocess.run([sys.executable, '-I', os.path.join(PIPE, 'build3.py'), os.path.join(work, 'rawall'), outd, os.path.join(work, 'stints')],
                   check=True, env=env)
    # 4) 가비지 타임·클러치
    subprocess.run([sys.executable, '-I', os.path.abspath(__file__), '--ctx', str(y), work, outd], check=True, env=env)
    # 5) 검사 후 바꾸기
    new = json.load(open(os.path.join(outd, f's{y}.json')))
    old_f = os.path.join(data, f's{y}.json')
    old = json.load(open(old_f)) if os.path.exists(old_f) else None
    nm, om = new['meta'], (old['meta'] if old else None)
    print('새 자료:', nm['first'], '~', nm['last'], nm['games'], '경기, 팀당', nm['team_games'], '경기, 기준 통과', nm['n_qual'], '명', flush=True)
    if om:
        print('지금 사이트:', om['last'], om['games'], '경기', flush=True)
        if nm['games'] < om['games']:
            print('새 자료의 경기 수가 지금보다 적어서 바꾸지 않습니다.'); return
        if om.get('has_rapm') and not nm.get('has_rapm'):
            print('새 자료로는 득실 영향(RAPM)을 계산하지 못해서 바꾸지 않습니다.'); return
        if nm['games'] == om['games'] and nm['last'] == om['last']:
            print('새 경기가 없어 바꿀 것이 없습니다.'); return
    shutil.copyfile(os.path.join(outd, f's{y}.json'), old_f)
    meta_text = open(os.path.join(outd, 'meta.json'), encoding='utf-8').read()
    open(meta_path, 'w', encoding='utf-8').write(meta_text)
    idx = os.path.join(site, 'index.html')
    html = open(idx, encoding='utf-8').read()
    open(idx, 'w', encoding='utf-8').write(replace_meta_in_html(html, meta_text))
    # 6) 선수 기본 정보(드래프트·출생 국가·키·몸무게): 이번 시즌 player_core로 새 선수까지 채운다. 실패해도 지수 갱신은 그대로 둔다
    try:
        core = os.path.join(work, f'player_core_{y}.parquet')
        urllib.request.urlretrieve(f'{REL}/espn_nba_player_core/player_core_{y}.parquet', core)
        sys.path.insert(0, PIPE)
        import make_bio
        left = make_bio.update_season(core, data, y)
        print('선수 기본 정보 갱신' + (f' (정보 없는 선수 {len(left)}명)' if left else ''))
    except Exception as e:
        print('선수 기본 정보는 이번에 갱신하지 못함:', e)
    # 7) 야투·3점·자유투 성공/시도 개수 (사이트 값과 모두 맞을 때만 붙임). 실패해도 지수 갱신은 그대로 둔다
    try:
        sys.path.insert(0, PIPE)
        import make_shots
        make_shots.process_year(data, y, os.path.join(work, 'rawall', f'player_box_{y}.parquet'), kinds=('s',))
    except Exception as e:
        print('슈팅 개수는 이번에 붙이지 못함:', e)
    ko = json.load(open(os.path.join(data, 'ko.json')))
    miss = sorted({r[1] for r in new['rows'] if r[1] not in ko})
    if miss: print('한글 이름이 없는 선수(영어 이름으로 표시됨):', ', '.join(miss))
    print('갱신 완료')


if __name__ == '__main__':
    if sys.argv[1] == '--ctx':
        run_ctx(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    else:
        main()
