"""선수 기본 정보(드래프트, 출생 국가, 키, 몸무게)를 data/bio.json으로 만든다.

원자료: sportsdataverse 릴리스 espn_nba_player_core의 시즌별 파일 player_core_<연도>.parquet (ESPN 선수 정보)
  https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_nba_player_core

bio.json = { ESPN 선수 번호: [드래프트, 국가, 키(cm), 몸무게(kg)] }
  드래프트: "연도|라운드|전체 순위" (예: "2012|2|35"), 언드래프티는 "U", 판단할 수 없으면 ""
  국가: ESPN의 출생 국가(birth_country)를 한글로. 국적(시민권) 자료는 ESPN에 없어서 출생지 기준이다.
        출생 국가가 비어 있고 출생 주(state)가 미국 주이면 미국, 캐나다 주(ON, MB 등)이면 캐나다로 본다.

드래프트 칸이 비어 있다고 모두 언드래프티는 아니다. 1988년까지는 드래프트가 3라운드 이상이었고 ESPN 자료에서
뒤 라운드 지명이 빠진 선수가 있다(예: 1985년 7라운드 마리오 엘리). 그래서 NBA 첫 시즌이 1992-93 이후인 선수만
언드래프티로 적고, 그보다 앞선 선수는 ""(확인 안 됨)으로 둔다. 첫 시즌 = 마지막 시즌 − 경력 연수(experience_years) + 1.

사용
  전체:  python -I pipeline/make_bio.py <player_core 파일 폴더> <사이트 data 폴더>
  한 시즌(자동 갱신): update_season(<player_core_연도.parquet>, <사이트 data 폴더>, 연도)
"""
import glob, json, os, sys

COUNTRY_KO = {
    'USA': '미국', 'Angola': '앙골라', 'Argentina': '아르헨티나', 'Australia': '오스트레일리아', 'Austria': '오스트리아',
    'Bahamas': '바하마', 'Belgium': '벨기에', 'Bosnia & Herzegovina': '보스니아 헤르체고비나', 'Brazil': '브라질',
    'British Virgin Islands': '영국령 버진아일랜드', 'Cameroon': '카메룬', 'Canada': '캐나다', 'Cape Verde': '카보베르데',
    'China': '중국', 'Colombia': '콜롬비아', 'Congo': '콩고', 'Croatia': '크로아티아', 'Cuba': '쿠바', 'Cyprus': '키프로스',
    'Czech Republic': '체코', 'Democratic Republic of Congo': '콩고민주공화국', 'Dominican Republic': '도미니카공화국',
    'Egypt': '이집트', 'England': '잉글랜드', 'Estonia': '에스토니아', 'Finland': '핀란드', 'France': '프랑스', 'Gabon': '가봉',
    'Georgia': '조지아', 'Germany': '독일', 'Ghana': '가나', 'Greece': '그리스', 'Guinea': '기니', 'Guyana': '가이아나',
    'Haiti': '아이티', 'Hungary': '헝가리', 'Iceland': '아이슬란드', 'Iran': '이란', 'Ireland': '아일랜드', 'Israel': '이스라엘',
    'Italy': '이탈리아', 'Jamaica': '자메이카', 'Japan': '일본', 'Latvia': '라트비아', 'Lebanon': '레바논', 'Lithuania': '리투아니아',
    'Macedonia': '북마케도니아', 'Mali': '말리', 'Mexico': '멕시코', 'Montenegro': '몬테네그로', 'Netherlands': '네덜란드',
    'New Zealand': '뉴질랜드', 'Nicaragua': '니카라과', 'Nigeria': '나이지리아', 'Panama': '파나마', 'Poland': '폴란드',
    'Portugal': '포르투갈', 'Puerto Rico': '푸에르토리코', 'Russia': '러시아', 'Scotland': '스코틀랜드', 'Senegal': '세네갈',
    'Serbia': '세르비아', 'Slovenia': '슬로베니아', 'South Africa': '남아프리카공화국', 'South Korea': '대한민국',
    'South Sudan': '남수단', 'Spain': '스페인', 'Sudan': '수단', 'Sweden': '스웨덴', 'Switzerland': '스위스', 'Taiwan': '대만',
    'Türkiye': '튀르키예', 'Turkey': '튀르키예', 'Ukraine': '우크라이나', 'Uruguay': '우루과이', 'Uzbekistan': '우즈베키스탄',
    'Venezuela': '베네수엘라', 'Virgin Islands': '미국령 버진아일랜드', 'West Germany': '서독', 'Yugoslavia': '유고슬라비아',
    'Zaire': '자이르',
}
# ESPN 자료에 출생 국가도 출생 주도 없는 선수: 직접 확인해 채운 값 (ESPN 자료가 아님). 확실하지 않은 선수는 비워 둠
COUNTRY_FIX = {
    '229': '미국',
    '254': '세인트빈센트 그레나딘',
    '347': '미국',
    '356': '미국',
    '362': '리투아니아',
    '412': '도미니카 연방',
    '434': '러시아',
    '503': '미국',
    '538': '미국',
    '543': '우크라이나',
    '584': '루마니아',
    '588': '콩고민주공화국',
    '655': '미국',
    '745': '리투아니아',
    '805': '조지아',
    '860': '조지아',
    '911': '미국',
    '999': '미국',
    '1009': '미국',
    '1010': '미국',
    '1029': '미국',
    '1068': '미국',
    '1596': '미국',
    '1694': '체코',
    '1728': '조지아',
    '1784': '리투아니아',
    '1939': '미국',
    '1961': '미국',
    '1985': '미국',
    '2016': '조지아',
    '2365': '미국',
    '2438': '러시아',
    '2441': '러시아',
    '2449': '미국',
    '2454': '미국',
    '2744': '리투아니아',
    '2770': '리투아니아',
    '2771': '러시아',
    '2772': '미국',
    '2789': '프랑스',
    '2804': '리투아니아',
    '2813': '리투아니아',
    '2815': '미국',
    '3205': '우크라이나',
    '3218': '가봉',
    '3443': '러시아',
    '3486': '레바논',
    '3535': '미국',
    '3618': '이집트',
    '3644': '미국',
    '3657': '미국',
    '3733': '트리니다드 토바고',
    '3743': '미국',
    '3744': '미국',
    '3751': '미국',
    '3765': '미국',
    '3779': '리투아니아',
    '3781': '미국',
    '3799': '에스토니아',
    '3805': '미국',
    '3818': '슬로바키아',
    '3882': '러시아',
    '4016': '탄자니아',
    '4165': '체코',
    '4229': '미국',
    '4289': '프랑스',
    '4298': '러시아',
    '6439': '미국',
    '6636': '우크라이나',
    '2491079': '미국',
    '2531047': '미국',
    '2585616': '북마케도니아',
    '2585637': '라트비아',
    '2968458': '튀니지',
    '3047256': '세르비아',
    '3102534': '프랑스',
    '3138120': '리투아니아',
    '3929321': '아르헨티나',
    '4011991': '보스니아 헤르체고비나',
    '4231914': '아르헨티나',
    '4432179': '미국',
    '4432452': '그리스',
    '4708972': '미국',
    '4711294': '미국',
    '4820852': '미국',
    '4870562': '미국',
    '4871137': '프랑스',
    '4871140': '세네갈',
    '4871143': '스페인',
    '4871145': '오스트레일리아',
    '4909710': '미국',
    '4981257': '덴마크',
    '4997528': '잉글랜드',
    '4997538': '보스니아 헤르체고비나',
    '4997539': '오스트레일리아',
    '5104156': '프랑스',
    '5157587': '오스트레일리아',
    '5159486': '중국',
    '5159895': '일본',
    '5159925': '세르비아',
    '5165257': '미국',
    '5184018': '브라질',
    '5214637': '프랑스',
    '5214989': '세르비아',
    '5217746': '중국',
    '5242502': '이스라엘'
}
US_STATES = set('AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY'.split())
CA_PROV = set('AB BC MB NB NL NS NT NU ON PE QC SK YT'.split())
FIRST_UNDRAFTED_OK = 1993   # 이 시즌(끝 연도) 이후에 데뷔한 선수만 빈 드래프트 칸을 언드래프티로 본다
CORE_FIRST = 1994           # player_core 자료가 시작하는 시즌 (1993-94)


def country_ko(country, state):
    if isinstance(country, str) and country:
        return COUNTRY_KO.get(country, country)
    if isinstance(state, str):
        if state in US_STATES: return '미국'
        if state in CA_PROV: return '캐나다'
    return ''


def _num(v):
    try:
        f = float(v)
        return None if f != f else f
    except (TypeError, ValueError):
        return None


def build(core):
    """core: player_core 여러 시즌을 합친 DataFrame → {선수 번호: [드래프트, 국가, 키, 몸무게]}"""
    core = core.sort_values('season')
    out = {}
    for aid, g in core.groupby('athlete_id'):
        last = lambda c: next((v for v in reversed(g[c].tolist()) if v is not None and v == v and v != ''), None)
        dy, dr, ds = _num(last('draft_year')), _num(last('draft_round')), _num(last('draft_selection'))
        if dy:
            draft = f"{int(dy)}|{int(dr) if dr else ''}|{int(ds) if ds else ''}"
        else:
            exp = _num(last('experience_years'))
            if exp:
                first = int(g.season.max()) - int(exp) + 1
            else:   # 경력 연수가 없으면 player_core에 처음 나온 시즌 (자료가 시작하는 1993-94에 이미 있던 선수는 알 수 없음)
                first = int(g.season.min()) if int(g.season.min()) > CORE_FIRST else None
            draft = 'U' if first and first >= FIRST_UNDRAFTED_OK else ''
        h, w = _num(last('height')), _num(last('weight'))
        out[str(int(aid))] = [draft, country_ko(last('birth_country'), last('birth_state')) or COUNTRY_FIX.get(str(int(aid)), ''),
                              round(h*2.54) if h else None, round(w*0.45359237) if w else None]
    return out


def site_ids(data_dir):
    ids = set()
    for f in glob.glob(os.path.join(data_dir, 's*.json')) + glob.glob(os.path.join(data_dir, 'p*.json')):
        if os.path.basename(f) == 'meta.json': continue
        ids.update(r[0] for r in json.load(open(f))['rows'])
    return ids


def write(bio, data_dir):
    with open(os.path.join(data_dir, 'bio.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(sorted(bio.items(), key=lambda kv: int(kv[0]))), fh, ensure_ascii=False, separators=(',', ':'))


def update_season(core_file, data_dir, y):
    """자동 갱신용: 이번 시즌 player_core로 이번 시즌 선수 정보를 새로 쓴다. 드래프트 판단에 필요한 경력은 그 파일에 들어 있다."""
    import pandas as pd
    path = os.path.join(data_dir, 'bio.json')
    bio = json.load(open(path)) if os.path.exists(path) else {}
    ids = {r[0] for r in json.load(open(os.path.join(data_dir, f's{y}.json')))['rows']}
    core = pd.read_parquet(core_file)
    new = build(core[core.athlete_id.astype(int).astype(str).isin(ids)])
    for k, v in new.items():
        old = bio.get(k)
        if old and old[0] and not v[0]: v[0] = old[0]          # 예전 시즌 자료에 있던 드래프트 정보는 지우지 않는다
        if old and old[1] and not v[1]: v[1] = old[1]
        bio[k] = v
    write(bio, data_dir)
    return sorted(ids - set(bio))


def main():
    import pandas as pd
    core_dir, data_dir = sys.argv[1:3]
    core = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(core_dir, 'player_core_*.parquet')))], ignore_index=True)
    bio = build(core)
    ids = site_ids(data_dir)
    keep = {k: v for k, v in bio.items() if k in ids}
    write(keep, data_dir)
    miss = sorted(ids - set(keep), key=int)
    print('사이트 선수', len(ids), '정보 있음', len(keep), '없음', len(miss))
    vals = list(keep.values())
    print('언드래프티', sum(v[0] == 'U' for v in vals), '드래프트 확인 안 됨', sum(v[0] == '' for v in vals),
          '국가 없음', sum(not v[1] for v in vals), '키 없음', sum(v[2] is None for v in vals))


if __name__ == '__main__':
    main()
