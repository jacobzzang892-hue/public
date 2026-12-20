"""야투·3점슛·자유투 성공 개수와 시도 개수(시즌 합계)를 시즌 파일에 붙인다.

시즌 파일의 성공률·경기당 시도는 build3.py가 반올림해 저장한 값이라, 거기서 '경기당 성공 개수'를 거꾸로 계산하면
0.1개씩 어긋날 수 있다. 그래서 같은 ESPN 박스스코어를 같은 기준으로 다시 더해 정확한 합계를 넣는다.
  정규시즌: build3.load와 같은 거름 (season_type 2, NBA 팀끼리, NBA컵 결승 제외), 출전 시간 > 0인 경기
  플레이오프: season_type 3, NBA 팀끼리, 출전 시간 > 0인 경기
넣는 곳: data/s<연도>.json, data/p<연도>.json 의 "sh": {선수 id: [FGM, FGA, 3PM, 3PA, FTM, FTA]}
붙이기 전에 사이트 행의 경기 수·성공률·경기당 시도와 모두 맞는지 확인하고, 하나라도 다르면 그 파일은 바꾸지 않는다.
사용: python make_shots.py <data 폴더> <연도...>   (박스스코어 parquet가 없으면 sportsdataverse 릴리스에서 받는다)
"""
import json, os, sys, tempfile, urllib.request
import pandas as pd

REL = 'https://github.com/sportsdataverse/sportsdataverse-data/releases/download'
NUM = ['minutes', 'field_goals_made', 'field_goals_attempted', 'three_point_field_goals_made',
       'three_point_field_goals_attempted', 'free_throws_made', 'free_throws_attempted']
COLS = NUM[1:]


def r1(x, d=1):
    return None if x is None else round(float(x), d)


def nba_only(p):
    tc = p.groupby('team_abbreviation').game_id.nunique()
    nba = set(tc[tc >= 0.5 * tc.max()].index)
    return p[p.team_abbreviation.isin(nba) & p.opponent_team_abbreviation.isin(nba)].copy()


def load_rs(raw, y, in_progress):
    p = raw[(raw.season_type == 2) & (raw.game_date >= pd.Timestamp(f"{y-1}-08-01")) & (raw.game_date <= pd.Timestamp(f"{y}-08-31"))].copy()
    p = nba_only(p)
    tc = p.groupby('team_abbreviation').game_id.nunique()
    extra = list(tc[tc > tc.median()].index)
    cup = None
    if y >= 2024 and len(extra) == 2:
        m = p[(p.team_abbreviation == extra[0]) & (p.opponent_team_abbreviation == extra[1]) & (p.game_date.dt.month == 12) & (p.game_date.dt.day <= 20)]
        ids = m.game_id.unique()
        if len(ids) == 1:
            cup = ids[0]; p = p[p.game_id != cup]
    if cup is None and in_progress:
        gg = p.drop_duplicates('game_id').copy(); gg['dd'] = gg.game_date.dt.normalize()
        cnt = gg.groupby('dd').game_id.nunique(); dd_team = set(zip(p.game_date.dt.normalize(), p.team_abbreviation))
        for r in gg[(gg.game_date.dt.month == 12) & (gg.game_date.dt.day >= 5) & (gg.game_date.dt.day <= 20)].itertuples():
            if cnt[r.dd] != 1:
                continue
            semi = [d for d in cnt.index if 0 < (r.dd - d).days <= 5 and cnt[d] == 2]
            if semi and all(any((d, t) in dd_team for d in semi) for t in (r.team_abbreviation, r.opponent_team_abbreviation)):
                p = p[p.game_id != r.game_id]; break
    return p


def load_po(raw, rs):
    nba = set(rs.team_abbreviation)   # 플레이오프는 팀마다 경기 수가 달라 정규시즌 팀 목록으로 거른다
    p = raw[raw.season_type == 3]
    return p[p.team_abbreviation.isin(nba) & p.opponent_team_abbreviation.isin(nba)].copy()


def totals(p):
    p = p[p.minutes > 0]
    a = p.groupby('athlete_id').agg(G=('game_id', 'nunique'), **{c: (c, 'sum') for c in COLS})
    return {str(int(float(i))): r for i, r in a.iterrows()}


def attach(path, tot):
    d = json.load(open(path))
    bad, sh = [], {}
    for row in d['rows']:
        pid, G = str(row[0]), row[6]
        t = tot.get(pid)
        if t is None:
            bad.append(f'{pid} {row[1]}: 박스스코어에 없음'); continue
        fgm, fga, tpm, tpa, ftm, fta = (int(t[c]) for c in COLS)
        # 행: ... 6=G ... 15=FG% 16=3P% 17=FT% 18=3PA/G 19=FTA/G, FGAG는 뒤쪽 열
        exp = [G, row[15], row[16], row[17], row[18], row[19]]
        got = [int(t.G), r1(100 * fgm / fga) if fga else None, r1(100 * tpm / tpa) if tpa else None,
               r1(100 * ftm / fta) if fta else None, r1(tpa / t.G), r1(fta / t.G)]
        if any(e != g and not (e is not None and g is not None and abs(e - g) < 0.051) for e, g in zip(exp, got)):
            bad.append(f'{pid} {row[1]}: 사이트 {exp} / 다시 더한 값 {got}')
            continue
        sh[pid] = [fgm, fga, tpm, tpa, ftm, fta]
    return d, sh, bad


def process_year(data_dir, y, parquet, kinds=('s', 'p')):
    """한 시즌: 박스스코어 parquet로 합계를 내서 시즌 파일에 붙인다. 바꾼 파일 이름 목록을 돌려준다."""
    raw = pd.read_parquet(parquet)
    raw['game_date'] = pd.to_datetime(raw['game_date']); raw['game_id'] = raw['game_id'].astype(str)
    for c in NUM:
        raw[c] = pd.to_numeric(raw[c], errors='coerce').fillna(0.0)
    meta = json.load(open(os.path.join(data_dir, 'meta.json')))
    inprog = any(m['y'] == y and m.get('in_progress') for m in meta['seasons'])
    rs = load_rs(raw, y, inprog)
    done = []
    for kind, p in (('s', rs), ('p', load_po(raw, rs))):
        path = os.path.join(data_dir, f'{kind}{y}.json')
        if kind not in kinds or not os.path.exists(path):
            continue
        d, sh, bad = attach(path, totals(p))
        if bad:
            print(f'{kind}{y}: 안 맞는 선수 {len(bad)}명 → 슈팅 개수를 붙이지 않음'); [print('   ', b) for b in bad[:8]]
            continue
        d['sh'] = sh
        with open(path, 'w') as fh:
            json.dump(d, fh, ensure_ascii=False, separators=(',', ':'))
        print(f'{kind}{y}: 슈팅 개수 {len(sh)}명 확인·저장'); done.append(path)
    return done


def main(data_dir, years):
    tmp = tempfile.mkdtemp()
    for y in years:
        f = os.path.join(tmp, f'player_box_{y}.parquet')
        urllib.request.urlretrieve(f'{REL}/espn_nba_player_boxscores/player_box_{y}.parquet', f)
        process_year(data_dir, y, f); os.remove(f)


if __name__ == '__main__':
    main(sys.argv[1], [int(a) for a in sys.argv[2:]])
