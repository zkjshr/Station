import csv, json, textwrap
from pathlib import Path
root=Path('/Volumes/MacSSD/Library/Unreal Projects/Godot_HelloWord')
asset=root/'docs/superpowers/paper_assets/2026-08-26-bim-wm-aic'
asset.mkdir(parents=True, exist_ok=True)
# Load source data
g5=json.load(open(root/'python/runs/bim_wm_smoke/wm_smoke/metrics.json'))
hub=json.load(open(root/'python/runs/bim_case_hub/eval/hub_heldout_metrics.json'))
what=json.load(open(root/'python/runs/bim_case_hub/eval/whatif_candidates.json'))
top=json.load(open(root/'python/runs/bim_case_hub/eval/top3_summary.json'))
audit=json.load(open(root/'runs/bim_case_hub/audit.json'))
# CSV helpers
def write_csv(name, fields, rows):
    with open(asset/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader(); w.writerows(rows)
# 1 audit
rows=[]
for k,n in audit['object_counts'].items():
    src=audit['sources_by_collection'].get(k,{})
    rows.append({'collection':k,'count':n,'auto_ifc':src.get('ifc',0),'sidecar':src.get('sidecar',0),'derived':src.get('derived',0),'notes':'synthetic IFC-like graph' if n else 'not present'})
write_csv('table1_bim_pipeline_audit.csv', ['collection','count','auto_ifc','sidecar','derived','notes'], rows)
# 2 efficiency
wm_total=(what['ctx_encode_total_ms']+what['rollout_total_ms'])/1000.0
micro=top['micro_wall_time_s']
write_csv('table2_efficiency.csv',
 ['stage','n_candidates','unit','horizon_sim_s','wall_time_s','per_candidate_s','candidates_per_s','source'],
 [
  {'stage':'WM what-if','n_candidates':10,'unit':'6 initial states x 10 macro steps','horizon_sim_s':60,'wall_time_s':f'{wm_total:.6f}','per_candidate_s':f"{what['candidate_ms_mean']/1000:.6f}",'candidates_per_s':f'{10/wm_total:.1f}','source':'whatif_candidates.json'},
  {'stage':'Microscopic validation','n_candidates':3,'unit':'3 episodes/candidate, 21 macro steps','horizon_sim_s':120,'wall_time_s':f'{micro:.3f}','per_candidate_s':f'{micro/3:.3f}','candidates_per_s':f'{3/micro:.3f}','source':'top3_summary.json'},
 ])
# 3 calibration
pc=g5['per_cell']
def row(name, rep, src):
    r=rep['report'] if name=='hub' else pc[name]
    return {'case':name,'n_episodes':r if name=='hub' else '', 'H_star_over_10':r['h_star'] if name!='hub' else rep['report']['h_star'], 'inv_acc':f"{(rep['report']['inv_acc'] if name=='hub' else r['inv_acc']):.3f}", 'action_sensitivity':f"{(rep['report']['action_sensitivity'] if name=='hub' else r['action_sensitivity']):.5f}", 'value_mse':f"{(rep['report']['value_mse'] if name=='hub' else r['value_mse']):.3f}", 'value_var':f"{(rep['report']['value_var'] if name=='hub' else r['value_var']):.3f}", 'source':src}
rows=[]
for name in ['train','P','L']:
    r=pc[name]
    rows.append({'case':name,'n_episodes':'','H_star_over_10':r['h_star'],'inv_acc':f"{r['inv_acc']:.3f}",'action_sensitivity':f"{r['action_sensitivity']:.5f}",'value_mse':f"{r['value_mse']:.3f}",'value_var':f"{r['value_var']:.3f}",'source':'g5 metrics.json'})
rows.append({'case':'hub_unseen','n_episodes':hub['n_episodes'],'H_star_over_10':hub['report']['h_star'],'inv_acc':f"{hub['report']['inv_acc']:.3f}",'action_sensitivity':f"{hub['report']['action_sensitivity']:.5f}",'value_mse':f"{hub['report']['value_mse']:.3f}",'value_var':f"{hub['report']['value_var']:.3f}",'source':'hub_heldout_metrics.json'})
write_csv('table3_calibration_unseen.csv', ['case','n_episodes','H_star_over_10','inv_acc','action_sensitivity','value_mse','value_var','source'], rows)
# compliance
write_csv('table4_compliance_gap.csv', ['axis','checkpoint_supports','scan_completed','levels','gap','status'],
 [{'axis':'sign compliance rate','checkpoint_supports':'yes (--compliance-cond)','scan_completed':'no','levels':'0.6 only in G5/G7','gap':'n/a','status':'Not a G7 result; do not claim inheritance gap without multi-compliance collection.'}])
# unseen summary similar
write_csv('table5_unseen_bim.csv', ['case','in_training','layouts_or_episodes','H_star','inv_acc','interpretation'],
 [
  {'case':'BIM smoke train','in_training':'yes','layouts_or_episodes':'2 seed-A layouts / 4 episodes','H_star':pc['train']['h_star'],'inv_acc':f"{pc['train']['inv_acc']:.3f}",'interpretation':'Smoke baseline only.'},
  {'case':'BIM P','in_training':'seen layouts/unseen policy','layouts_or_episodes':'2 episodes','H_star':pc['P']['h_star'],'inv_acc':f"{pc['P']['inv_acc']:.3f}",'interpretation':'Policy extrapolation fails H*.'},
  {'case':'BIM L','in_training':'heldout seed-B layouts','layouts_or_episodes':'4 episodes (G5 smoke artifact)','H_star':pc['L']['h_star'],'inv_acc':f"{pc['L']['inv_acc']:.3f}",'interpretation':'Only first-step horizon passes.'},
  {'case':'hub','in_training':'no','layouts_or_episodes':f"0 training layouts / {hub['n_episodes']} eval episodes",'H_star':hub['report']['h_star'],'inv_acc':f"{hub['report']['inv_acc']:.3f}",'interpretation':'Unseen larger hub; H*=0, pipeline/ordering result only.'},
 ])
# design search
micro_map={r['candidate_id']:r for r in top['summary']}
rows=[]
for c in what['candidates']:
    m=micro_map.get(c['id'])
    rows.append({'candidate_id':c['id'],'actions':'/'.join(map(str,c['actions'])),'wm_value':f"{c['wm_value_mean']:.3f}",'wm_roll_reward':f"{c['wm_roll_reward_mean']:.3f}",'wm_rank':c['wm_rank_by_value'],'micro_60s_reward_mean':f"{m['cum_reward_10_macro_mean']:.3f}" if m else '', 'micro_120s_reward_mean':f"{m['cum_reward_120s_mean']:.3f}" if m else '', 'evacuated_120s_mean':f"{m['evacuated_120s_mean']:.1f}" if m else '', 'micro_rank':m['micro_rank_by_120s_reward'] if m else '', 'in_micro_top3':'yes' if m else 'no', 'source':'whatif_candidates.json + top3_summary.json'})
write_csv('table6_design_search.csv', ['candidate_id','actions','wm_value','wm_roll_reward','wm_rank','micro_60s_reward_mean','micro_120s_reward_mean','evacuated_120s_mean','micro_rank','in_micro_top3','source'], rows)
# Mermaid figures
figs={
'fig1_pipeline.mmd': '''flowchart LR
  IFC[IFC / IFC-like BIM] --> VAL[Schema validator + audit]
  SIDE[Sidecar semantics] --> VAL
  VAL --> GRAPH[Canonical BIM evacuation graph]
  GRAPH --> GODOT[Godot layout + navmesh]
  GODOT --> SIM[Microscopic crowd simulation]
  SIM --> DATA[Cell graph episodes]
  DATA --> WM[BIM-conditioned world model]
  WM --> CAND[10 sign-target candidates]
  CAND --> TOP[Top-k microscopic review]
  TOP --> TABLE[AiC tables and limitations]
''',
'fig2_ifc_to_graph.mmd': '''flowchart TD
  SP[IfcSpace polygon] --> CELL[Floor bounds / spawn spaces]
  WALL[IfcWall / Column / Furniture] --> OBS[Obstacle segments or polygons]
  DOOR[IfcDoor + width Pset] --> EXIT[Exit nodes with effective width]
  SIGN[Sign / furniture proxy + Pset] --> SIGNNODE[Sign nodes with position, yaw, candidate exits]
  SIDE[Sidecar enrichment] --> MISS[Missing exits, signs, demand, source tags]
  CELL --> G[Typed evacuation graph]
  OBS --> G
  EXIT --> G
  SIGNNODE --> G
  MISS --> G
  G --> NAV[Navmesh walkable/connect edges]
  G --> WM[World-model static context]
''',
'fig3_wm_architecture.mmd': '''flowchart LR
  S[Cell state graph: density/speed/intent/walkable] --> ENC[R-GCN state encoder]
  ENC --> Z[z_t latent state]
  L[Static layout graph] --> CTX[R-GCN context encoder]
  A[Sign-to-exit action edges] --> CTX
  CTX --> C[c_t context]
  Z --> GRU[GRU transition]
  C --> GRU
  GRU --> ZN[z_{t+1}]
  ZN --> D[Density/kinematics/intent decoders]
  ZN --> E[Exit queue/throughput decoder]
  ZN --> V[Value/reward decoder for what-if]
'''
}
for name,txt in figs.items(): (asset/name).write_text(txt)
# Simple SVGs
def svg_boxes(title, steps, path):
    w=140*len(steps)+40
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="180" viewBox="0 0 {w} 180">',
           f'<rect width="100%" height="100%" fill="white"/>',
           f'<text x="{w/2}" y="30" text-anchor="middle" font-family="Arial" font-size="20" font-weight="bold">{title}</text>']
    for i,s in enumerate(steps):
        x=20+i*140; y=70
        parts += [f'<rect x="{x}" y="{y}" width="120" height="60" rx="8" fill="#eef5ff" stroke="#2b6cb0" stroke-width="2"/>',
                  f'<text x="{x+60}" y="{y+35}" text-anchor="middle" font-family="Arial" font-size="13">{s}</text>']
        if i:
            parts += [f'<line x1="{x-20}" y1="100" x2="{x}" y2="100" stroke="#2b6cb0" stroke-width="2" marker-end="url(#arrow)"/>']
    parts += ['<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#2b6cb0"/></marker></defs>','</svg>']
    path.write_text('\n'.join(parts))
svg_boxes('BIM-conditioned world-model pipeline', ['IFC/BIM','Audit','Graph','Godot','Simulation','WM','Candidates','Review'], asset/'fig1_pipeline.svg')
svg_boxes('IFC-to-graph mapping', ['Space','Walls','Doors','Signs','Sidecar','Graph'], asset/'fig2_ifc_to_graph.svg')
svg_boxes('World model', ['State graph','R-GCN','z_t','Context + action','GRU','Decoders'], asset/'fig3_wm_architecture.svg')
# machine-readable asset manifest
manifest={'asset_dir':str(asset),'tables':['table1_bim_pipeline_audit.csv','table2_efficiency.csv','table3_calibration_unseen.csv','table4_compliance_gap.csv','table5_unseen_bim.csv','table6_design_search.csv'],'figures':['fig1_pipeline.mmd','fig1_pipeline.svg','fig2_ifc_to_graph.mmd','fig2_ifc_to_graph.svg','fig3_wm_architecture.mmd','fig3_wm_architecture.svg'],'source_json':['python/runs/bim_case_hub/audit.json','python/runs/bim_case_hub/eval/hub_heldout_metrics.json','python/runs/bim_case_hub/eval/whatif_candidates.json','python/runs/bim_case_hub/eval/top3_summary.json']}
(asset/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
print('wrote', asset)
