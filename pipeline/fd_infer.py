"""누가 파울을 얻어냈는지(파울 유도자) 플레이바이플레이에서 찾는다.
ESPN은 2005-06 ~ 2016-17에만 'X draws the foul'을 적었다. 그 뒤 시즌은 자유투가 따라온 파울에 한해
'그 파울 직후, 같은 시각에 상대 팀이 던진 첫 자유투의 슈터'를 유도자로 본다(테크니컬 자유투 제외).
자유투가 없는 파울(팀 파울 한도 전의 일반 파울, 공격자 파울)은 이 방법으로 찾을 수 없다.
"""
import numpy as np, pandas as pd, pyarrow.parquet as pq

OFF_T = {'Offensive Charge', 'Offensive Foul'}
SH_T = {'Shooting Foul'}
NS_T = {'Personal Foul', 'Loose Ball Foul', 'Personal Take Foul', 'Transition Take Foul', 'Flagrant Foul Type 1', 'Flagrant Foul Type 2',
        'Clear Path Foul', 'Away from Play Foul', 'Inbound Foul'}
COLS = ['season_type', 'game_id', 'game_date', 'game_play_number', 'period_number', 'clock_display_value', 'type_text', 'team_id', 'athlete_id_1', 'athlete_id_2']
aid_s = lambda v: None if pd.isna(v) else str(int(float(v)))

def load(pbp_dir, y, season_type):
    t = pq.read_table(f'{pbp_dir}/play_by_play_{y}.parquet', columns=COLS).to_pandas()
    t = t[t.season_type == season_type].copy()
    t['game_id'] = t.game_id.astype(str); t['game_date'] = pd.to_datetime(t.game_date)
    t['game_play_number'] = pd.to_numeric(t.game_play_number, errors='coerce')
    return t.sort_values(['game_id', 'game_play_number']).reset_index(drop=True)

def infer(t, look=12):
    """반환: 파울 행마다 (game_id, game_date, 종류 SH/NS/OFF, 범한 선수, 기록된 유도자, 자유투로 찾은 유도자)"""
    tt = t.type_text.fillna('').values; team = t.team_id.values; a1 = t.athlete_id_1.values; a2 = t.athlete_id_2.values
    gid = t.game_id.values; per = t.period_number.values; clk = t.clock_display_value.values
    isft = np.array([s.startswith('Free Throw') and 'Technical' not in s for s in tt])
    rows = []
    for i in np.where(np.isin(tt, list(OFF_T | SH_T | NS_T)))[0]:
        k = 'OFF' if tt[i] in OFF_T else ('SH' if tt[i] in SH_T else 'NS')
        ft = None
        if k != 'OFF':
            for j in range(i + 1, min(i + 1 + look, len(tt))):
                if gid[j] != gid[i] or per[j] != per[i] or clk[j] != clk[i]: break
                if isft[j] and team[j] != team[i]: ft = aid_s(a1[j]); break
        rows.append((gid[i], k, aid_s(a1[i]), aid_s(a2[i]), ft))
    r = pd.DataFrame(rows, columns=['game_id', 'k', 'fouler', 'drawn_rec', 'drawn_ft'])
    return r.merge(t[['game_id', 'game_date']].drop_duplicates('game_id'), on='game_id')
