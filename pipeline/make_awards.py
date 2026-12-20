"""선수별·시즌별 수상 기록(data/awards.json)을 만든다.

입력
  1. Basketball-Reference 데이터셋 (github.com/sumitrodatta/bball-reference-datasets 의 Data 폴더)
     Player Award Shares.csv  MVP·DPOY·신인왕·식스맨·MIP·클러치 (투표 순위 포함, 2024-25까지)
     End of Season Teams.csv  올-NBA·올-디펜시브·올-루키 (2024-25까지)
     All-Star Selections.csv  올스타 선정 (2025-26까지, replaced=부상 등으로 불참)
     Player Totals.csv        선수-팀-시즌 (bref 선수 id ↔ 사이트(ESPN) 선수 id 연결용)
  2. pipeline/awards_manual.json  위 데이터셋에 없는 수상(파이널 MVP 등)과 2025-26 정규 수상
  3. data/s{y}.json, data/p{y}.json  사이트 선수 목록, 플레이오프 시리즈 결과(우승 팀)

출력  data/awards.json  {ESPN 선수 id: [[시즌, 코드, 부가정보], ...]}
  시즌은 끝나는 해(2026 = 2025-26). 1993-94 이전 수상도 1994년 이후 사이트에 나오는 선수라면 넣는다.
  코드: MVP DPOY ROY SMOY MIP CPOY / AN1~3 AD1~2 AR1~2 / AS(올스타) ASX(선정됐으나 불참)
        ASMVP FMVP ECFMVP WCFMVP CUPMVP CUPT SPORT TEAMMATE HUSTLE CHAMP
        vMVP vDPOY vROY vSMOY vMIP vCPOY (투표 순위: 부가정보 [순위, 득표율])
사용: python make_awards.py <bref Data 폴더> <site data 폴더>
"""
import collections, json, os, re, sys, unicodedata
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FIRST_SITE = 1994
BREF2ESPN = {'BRK': 'BKN', 'NJN': 'NJ', 'CHO': 'CHA', 'CHH': 'CHA', 'GSW': 'GS', 'NOP': 'NO', 'NOH': 'NO', 'NOK': 'NO',
             'NYK': 'NY', 'PHO': 'PHX', 'SAS': 'SA', 'UTA': 'UTAH', 'WAS': 'WSH', 'WSB': 'WSH'}
VOTE = {'nba mvp': 'MVP', 'nba dpoy': 'DPOY', 'nba roy': 'ROY', 'nba smoy': 'SMOY', 'nba mip': 'MIP', 'nba clutch_poy': 'CPOY'}
TEAMS = {('All-NBA', '1st'): 'AN1', ('All-NBA', '2nd'): 'AN2', ('All-NBA', '3rd'): 'AN3',
         ('All-Defense', '1st'): 'AD1', ('All-Defense', '2nd'): 'AD2', ('All-Rookie', '1st'): 'AR1', ('All-Rookie', '2nd'): 'AR2'}


def norm(n):
    n = str(n).translate(str.maketrans({'ı': 'i', 'ł': 'l', 'Ł': 'L', 'ø': 'o', 'Ø': 'O', 'đ': 'd', 'Đ': 'D', 'ß': 'ss'}))
    n = unicodedata.normalize('NFD', n).encode('ascii', 'ignore').decode().lower()
    n = re.sub(r'\b(jr|sr|ii|iii|iv)\.?$', '', n.strip())
    return re.sub(r'[^a-z0-9]', '', n)


def site_players(data_dir):
    """시즌 -> {정규화 이름: {ESPN id}}, 시즌 -> {(정규화 이름, 팀): id}, id -> 표시 이름"""
    by_name, by_team, names, years = {}, {}, {}, []
    roster = {}
    for f in sorted(os.listdir(data_dir)):
        m = re.fullmatch(r'([sp])(\d{4})\.json', f)
        if not m:
            continue
        y = int(m.group(2)); years.append(y)
        d = json.load(open(os.path.join(data_dir, f)))
        for r in d['rows']:
            pid, nm, tm = str(r[0]), r[1], r[2]
            by_name.setdefault(y, collections.defaultdict(set))[norm(nm)].add(pid)
            by_team.setdefault(y, {})[(norm(nm), tm)] = pid
            roster.setdefault((y, tm), {})[pid] = nm
            names[pid] = nm
    return by_name, by_team, names, sorted(set(years)), roster


def loose_match(bref_name, cands):
    """같은 시즌·같은 팀 선수 중 성이 같고 이름 첫 글자(또는 별명)가 맞는 사람"""
    bt = [norm(t) for t in str(bref_name).replace('-', ' ').split() if norm(t) not in ('', 'jr', 'sr', 'ii', 'iii', 'iv')]
    if not bt:
        return None
    hit = []
    for pid, nm in cands.items():
        st = [norm(t) for t in nm.replace('-', ' ').split() if norm(t) not in ('', 'jr', 'sr', 'ii', 'iii', 'iv')]
        if not st or st[-1] != bt[-1]:
            continue
        first = ''.join(bt[:-1])
        if (st[0][:1] == bt[0][:1]) or (first and first in norm(nm)):
            hit.append(pid)
    return hit[0] if len(hit) == 1 else None


def main(bref_dir, data_dir):
    by_name, by_team, names, years, roster = site_players(data_dir)
    last_site = max(years)
    tot = pd.read_csv(os.path.join(bref_dir, 'Player Totals.csv'))
    tot = tot[tot.lg == 'NBA']

    # 1) bref id -> ESPN id : 1994년 이후 같은 시즌 이름(필요하면 팀)으로 맞춘 결과의 최빈값
    votes = collections.defaultdict(collections.Counter)
    seasons_of = collections.defaultdict(set)
    dup = tot.groupby(['season', tot.player.map(norm)]).player_id.nunique()
    for r in tot.itertuples():
        seasons_of[r.player_id].add(r.season)
        if r.season < FIRST_SITE or r.season not in by_name or r.team.endswith('TM') or r.team == 'TOT':
            continue
        n, tm = norm(r.player), BREF2ESPN.get(r.team, r.team)
        cand = by_name[r.season].get(n, set())
        pid = None
        if len(cand) == 1 and dup.get((r.season, n), 1) == 1:
            pid = next(iter(cand))
        elif cand:
            pid = by_team[r.season].get((n, tm))
        if pid is None:
            pid = loose_match(r.player, roster.get((r.season, tm), {}))
        if pid:
            votes[r.player_id][pid] += 1
    bref2espn = {b: c.most_common(1)[0][0] for b, c in votes.items()}
    man = json.load(open(os.path.join(HERE, 'awards_manual.json')))
    bref2espn.update(man.get('BREF_ALIAS', {}))
    # 한 ESPN id에 bref id가 둘 이상 붙으면 문제 (동명이인 오연결)
    rev = collections.defaultdict(list)
    for b, e in bref2espn.items():
        rev[e].append(b)
    clash = {e: bs for e, bs in rev.items() if len(bs) > 1}

    out = collections.defaultdict(list)
    problems = []

    def add_bref(bid, season, code, extra=None, label=''):
        e = bref2espn.get(bid)
        if e is None:
            if max(seasons_of.get(bid, {0})) >= FIRST_SITE:
                problems.append(f'연결 안 됨: {label} ({bid}) {season} {code}')
            return
        out[e].append([int(season), code] + ([extra] if extra is not None else []))

    # 이름 -> bref id (그 시즌 Player Totals에서)
    name_idx = collections.defaultdict(lambda: collections.defaultdict(set))
    for r in tot.itertuples():
        name_idx[r.season][norm(r.player)].add(r.player_id)

    def add_name(name, season, code, extra=None):
        season = int(season)
        bids = name_idx.get(season, {}).get(norm(name), set())
        if len(bids) == 1:
            return add_bref(next(iter(bids)), season, code, extra, name)
        # Player Totals에 아직 없는 시즌이면 사이트 선수 목록으로 직접
        cand = by_name.get(season, {}).get(norm(name), set())
        if len(cand) == 1:
            out[next(iter(cand))].append([season, code] + ([extra] if extra is not None else []))
            return
        if season >= FIRST_SITE or bids:
            problems.append(f'이름으로 못 찾음: {name} {season} {code} (후보 {len(bids) or len(cand)})')

    # 2) 투표 수상 (2024-25까지)
    sh = pd.read_csv(os.path.join(bref_dir, 'Player Award Shares.csv'))
    sh = sh[sh.award.isin(VOTE)]
    sh = sh.assign(key=sh.pts_won.fillna(sh.share * sh.pts_max))
    sh = sh.assign(rank=sh.groupby(['season', 'award']).key.rank(method='min', ascending=False))
    for r in sh.itertuples():
        code = VOTE[r.award]
        share = None if pd.isna(r.share) else round(float(r.share), 3)
        if bool(r.winner):
            add_bref(r.player_id, r.season, code, share, r.player)
        if not pd.isna(r.rank):
            add_bref(r.player_id, r.season, 'v' + code, [int(r.rank), share], r.player)

    # 3) 올-NBA·올-디펜시브·올-루키
    et = pd.read_csv(os.path.join(bref_dir, 'End of Season Teams.csv'))
    for r in et[et.lg == 'NBA'].itertuples():
        code = TEAMS.get((r.type, r.number_tm))
        if code:
            add_bref(r.player_id, r.season, code, None, r.player)

    # 4) 올스타 선정
    a = pd.read_csv(os.path.join(bref_dir, 'All-Star Selections.csv'))
    for r in a[a.lg == 'NBA'].itertuples():
        add_bref(r.player_id, r.season, 'ASX' if str(r.replaced).upper() == 'TRUE' else 'AS', None, r.player)

    # 5) 수작업 목록
    for code in ['FMVP', 'ECFMVP', 'WCFMVP', 'ASMVP', 'CUPMVP', 'CUPT', 'SPORT', 'TEAMMATE', 'HUSTLE']:
        for season, ns in man[code].items():
            for n in ns:
                add_name(n, season, code)
    s26 = man['S2026']
    have26 = set(sh.season) | set(et.season)
    if 2026 not in have26:  # 데이터셋이 2025-26을 채우면 그쪽을 쓴다
        for code, rows in s26['votes'].items():
            for n, rank, share in rows:
                if rank == 1:
                    add_name(n, 2026, code, share)
                add_name(n, 2026, 'v' + code, [rank, share])
        for code in ['AN1', 'AN2', 'AN3', 'AD1', 'AD2', 'AR1', 'AR2']:
            for n in s26[code]:
                add_name(n, 2026, code)

    # 6) 우승: 1994년 이후는 플레이오프에서 우승 팀으로 뛴 선수, 그 전은 우승 팀 명단(bref)
    for y in years:
        f = os.path.join(data_dir, f'p{y}.json')
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        auto = [t for t, ss in d['meta'].get('series', {}).items() if len(ss) == 4 and all(s[1] > s[2] for s in ss)]
        champ = man['CHAMP'].get(str(y))
        if champ is None and len(auto) == 1 and not d['meta'].get('in_progress'):
            champ = auto[0]  # 목록에 아직 없는 새 시즌: 네 시리즈를 모두 이긴 팀
        if champ is None:
            if not d['meta'].get('in_progress'):
                problems.append(f'{y} 우승 팀이 목록에 없음 (자동 판정 {auto})')
            continue
        if auto and auto != [champ]:
            problems.append(f'{y} 우승 팀 불일치: 목록 {champ}, 시리즈 기록 {auto}')
        for r in d['rows']:
            if r[2] == champ:
                out[str(r[0])].append([y, 'CHAMP'])
    for season, team in man['CHAMP_PRE'].items():
        for r in tot[(tot.season == int(season)) & (tot.team == team)].itertuples():
            add_bref(r.player_id, int(season), 'CHAMP', None, r.player)

    # 정리: 사이트에 없는 시즌(진행 중 시즌 이후)은 버리고, 중복 제거, 시즌·중요도 순
    ORDER = ['CHAMP', 'FMVP', 'MVP', 'ECFMVP', 'WCFMVP', 'DPOY', 'ROY', 'SMOY', 'MIP', 'CPOY', 'AN1', 'AN2', 'AN3',
             'AD1', 'AD2', 'AR1', 'AR2', 'AS', 'ASX', 'ASMVP', 'CUPMVP', 'CUPT', 'SPORT', 'TEAMMATE', 'HUSTLE',
             'vMVP', 'vDPOY', 'vROY', 'vSMOY', 'vMIP', 'vCPOY']
    res = {}
    for pid, lst in out.items():
        seen, keep = set(), []
        for e in lst:
            k = (e[0], e[1])
            if k in seen or e[0] > last_site:
                continue
            seen.add(k); keep.append(e)
        # 수상자는 같은 투표의 1위 줄을 따로 두지 않는다
        win = {(e[0], e[1]) for e in keep if not e[1].startswith('v')}
        keep = [e for e in keep if not (e[1].startswith('v') and (e[0], e[1][1:]) in win)]
        keep.sort(key=lambda e: (e[0], ORDER.index(e[1])))
        res[pid] = keep
    with open(os.path.join(data_dir, 'awards.json'), 'w') as f:
        json.dump(res, f, ensure_ascii=False, separators=(',', ':'))
    print(f'선수 {len(res)}명, 항목 {sum(map(len, res.values()))}개 → awards.json')
    for e, bs in clash.items():
        print('같은 ESPN id에 bref id 여러 개:', names.get(e), bs)
    for p in problems:
        print(p)
    return res


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
