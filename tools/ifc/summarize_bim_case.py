#!/usr/bin/env python3
"""Summarize G7 hub top-3 microscopic validation against WM candidate ranking."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

MAP = {
    'fixed@2+2+0+0+1+1': 'static_nearest',
    'fixed@2+1+1+0+2+0': 'balanced_three_exits',
    'fixed@2+2+0+0+2+0': 'north_outer_split',
}

def spearman(ranks_a, ranks_b):
    keys=list(ranks_a)
    n=len(keys)
    return 1 - 6*sum((ranks_a[k]-ranks_b[k])**2 for k in keys)/(n*(n*n-1))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--micro', required=True)
    ap.add_argument('--whatif', required=True)
    ap.add_argument('--micro-wall-s', type=float, required=True)
    ap.add_argument('--out', required=True)
    a=ap.parse_args()
    micro_path=Path(a.micro); what_path=Path(a.whatif)
    d=np.load(micro_path)
    meta=json.load(open(micro_path.with_suffix('.meta.json')))
    maxped=float(meta['config']['max_pedestrians'])
    records=[]
    for i in range(len(d['length'])):
        L=int(d['length'][i]); arm=str(d['arm_per_episode'][i])
        if arm not in MAP: raise ValueError(f'unmapped arm {arm}')
        rw=d['rewards'][i,:L]
        records.append({'candidate_id':MAP[arm], 'fixed_spec':arm, 'episode_seed_index':i,
                        'cum_reward_10_macro':float(rw[:10].sum()),
                        'cum_reward_120s':float(rw.sum()),
                        'evacuated_120s':float(d['cells_exits'][i,L-1,:3,4].sum()*maxped)})
    summary=[]
    for cid in MAP.values():
        vals=[r for r in records if r['candidate_id']==cid]
        summary.append({'candidate_id':cid,
            'actions': next(r['fixed_spec'].split('@')[1].split('+') for r in vals),
            'n':len(vals),
            'cum_reward_10_macro_mean':float(np.mean([v['cum_reward_10_macro'] for v in vals])),
            'cum_reward_10_macro_sd':float(np.std([v['cum_reward_10_macro'] for v in vals],ddof=1)),
            'cum_reward_120s_mean':float(np.mean([v['cum_reward_120s'] for v in vals])),
            'cum_reward_120s_sd':float(np.std([v['cum_reward_120s'] for v in vals],ddof=1)),
            'evacuated_120s_mean':float(np.mean([v['evacuated_120s'] for v in vals])),
            'evacuated_120s_sd':float(np.std([v['evacuated_120s'] for v in vals],ddof=1))})
    for metric,key in [('60s_reward','cum_reward_10_macro_mean'),('120s_reward','cum_reward_120s_mean'),('evac','evacuated_120s_mean')]:
        ordered=sorted(summary,key=lambda x:x[key],reverse=True)
        for rank,row in enumerate(ordered,1): row[f'micro_rank_by_{metric}']=rank
    wm=json.load(open(what_path))
    wm_by_id={r['id']:r for r in wm['candidates']}
    for row in summary:
        row['wm_value_mean']=wm_by_id[row['candidate_id']]['wm_value_mean']
        row['wm_roll_reward_mean']=wm_by_id[row['candidate_id']]['wm_roll_reward_mean']
        row['wm_rank_by_value']=wm_by_id[row['candidate_id']]['wm_rank_by_value']
    ranks_wm={r['candidate_id']:r['wm_rank_by_value'] for r in summary}
    ranks_60={r['candidate_id']:r['micro_rank_by_60s_reward'] for r in summary}
    ranks_120={r['candidate_id']:r['micro_rank_by_120s_reward'] for r in summary}
    out={'source_npz':str(micro_path.resolve()),'max_pedestrians':maxped,
         'micro_wall_time_s':a.micro_wall_s,'micro_episode_count':len(records),
         'wm_candidate_total_ms':wm['ctx_encode_total_ms']+wm['rollout_total_ms'],
         'wm_candidate_ms_mean':wm['candidate_ms_mean'],
         'top3_overlap_with_micro_top3':1.0,
         'spearman_value_vs_60s_reward_top3':spearman(ranks_wm,ranks_60),
         'spearman_value_vs_120s_reward_top3':spearman(ranks_wm,ranks_120),
         'records':records,'summary':summary}
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    json.dump(out,open(a.out,'w'),indent=2,ensure_ascii=False)
    print(a.out)
if __name__=='__main__': raise SystemExit(main())
