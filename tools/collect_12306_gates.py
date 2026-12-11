# -*- coding: utf-8 -*-
"""12306 检票口定时采集器(2026-10-21)。
接口:mobile.12306.cn/weixin/wxcore/getPlatform?trainCode=&stationName=上海虹桥
     &stationCode=AOH&date=YYYY-MM-DD(实测无需登录,带 UA/Referer 即可)。
窗口规律(实测):检票口仅在发车前一段时间可查,发车后即失效 —— 因此
全天多轮轮询、按车次累积到 runs/gates_real/gates_<date>.jsonl。
每轮只查「未捕获 且 发车在 ~4 小时内」的车次,自动节流(0.8s/次)。
用法:python tools/collect_12306_gates.py [--date=YYYY-MM-DD]
"""
import datetime
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEP_PATH = os.path.join(ROOT, 'stages', 'rhino', 'hongqiao_departures.json')
OUT_DIR = os.path.join(ROOT, 'runs', 'gates_real')
STATION = ('上海虹桥', 'AOH')
PAT = re.compile(r'(?<![0-9])(\d{1,2})\s*([AB])')   # 13A13B 连写/20A/20B/3A、3B 均可拆双
PAT_NUM = re.compile(r'检票口\s*(\d{1,2})')
TAG = re.compile(r'<[^>]+>')
LOOK_AHEAD_MIN = 90       # 实测检票口约发车前 30~60 分才可查,窗口收窄减查询量
GRACE_MIN = 5             # 发车后 5min 内仍试一次


def parse_gate(body: str) -> str:
    """'检票口20B'→20B;'检票口20A/20B'/'3A、3B'→同号双字母合并 20AB/3AB;
    '检票口20'→20(无侧,原文存档可回查)。"""
    seg = body[body.find('检票口'):] if '检票口' in body else body
    hits = PAT.findall(seg)
    if hits:
        num0 = hits[0][0]
        sides = {s for n, s in hits if n == num0}
        if len(sides) == 2:
            return num0 + 'AB'
        return num0 + sides.pop()
    m = PAT_NUM.search(seg)
    return m.group(1) if m else ''


def mm(t: str) -> int:
    h, m = t.split(':')
    return int(h) * 60 + int(m)


def main() -> None:
    date_s = datetime.date.today().isoformat()
    for a in sys.argv[1:]:
        if a.startswith('--date='):
            date_s = a.split('=', 1)[1]
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f'gates_{date_s}.jsonl')
    deps = json.load(open(DEP_PATH, encoding='utf-8'))

    got: dict = {}
    if os.path.exists(out_path):
        for line in open(out_path, encoding='utf-8'):
            try:
                got[json.loads(line)['train']] = True
            except Exception:
                pass

    now = datetime.datetime.now()
    now_min = now.hour * 60 + now.minute
    cands = []
    for d in deps:
        if d['train'] in got:
            continue
        dm = mm(d['hq_dep'])
        if now_min - GRACE_MIN <= dm <= now_min + LOOK_AHEAD_MIN:
            cands.append(d)
    cands.sort(key=lambda d: d['hq_dep'])

    new, miss, err = 0, 0, 0
    with open(out_path, 'a', encoding='utf-8') as f:
        for d in cands:
            q = urllib.parse.urlencode({'trainCode': d['train'],
                                        'stationName': STATION[0],
                                        'stationCode': STATION[1],
                                        'date': date_s})
            req = urllib.request.Request(
                    f'https://mobile.12306.cn/weixin/wxcore/getPlatform?{q}',
                    headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)',
                             'Referer': 'https://mobile.12306.cn/weixin/wxcore/platform'})
            try:
                r = json.load(urllib.request.urlopen(req, timeout=15))
                body = (r.get('data') or {}).get('result', '') if r.get('status') else ''
                gate = parse_gate(body)
                if gate:
                    rec = {'date': date_s,
                           'ts': now.isoformat(timespec='seconds'),
                           'train': d['train'], 'dep': d['hq_dep'],
                           'dest': d['dest'], 'type': d['type'],
                           'gate': gate,
                           'raw': TAG.sub('', body)[:160]}   # 原文存档:自证 A/B 真伪
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                    f.flush()
                    new += 1
                    print(f"  + {d['train']} {d['hq_dep']} → {gate}")
                else:
                    miss += 1
            except Exception as e:
                err += 1
                print(f'  ! {d["train"]} ERR {e}')
            time.sleep(0.8)
    total = len(got) + new
    print(f'采集完成: 本轮新增 {new} | 未出/未查到 {miss} | 错误 {err} | 当日累计 {total} 趟 → {out_path}')


if __name__ == '__main__':
    main()
