from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

ART = Path('artifacts')
OUT = Path('dashboard/index.html')

metrics = pd.read_csv(ART/'model_metrics.csv')
preds = pd.read_csv(ART/'predictions.csv', parse_dates=['timestamp'])
locs = pd.read_csv(ART/'location_summary.csv')
segments = pd.read_csv(ART/'segment_metrics.csv')

hourly = preds.copy()
hourly['hour'] = hourly['timestamp'].dt.hour
hourly = hourly.groupby(['location','hour'], as_index=False).agg(
    actual=('occupancy_count','mean'), prediction=('prediction','mean'), capacity=('capacity','first')
)

layout = {
    'Central Library': [24, 28],
    'Main Cafeteria': [48, 50],
    'Student Center': [58, 33],
    'Campus Gym': [78, 24],
    'Lecture Complex': [39, 20],
    'Hostel Mess': [73, 61],
    'Sports Ground': [84, 45],
}

cards = ''.join(
    f"<div class='card'><b>{row.model}</b><span>MAE {row.mae:.1f}</span><span>WMAPE {row.wmape:.1%}</span><span>High-crowd F1 {row.high_crowd_f1:.2f}</span></div>"
    for row in metrics.itertuples()
)

points = []
for row in locs.itertuples():
    x,y = layout[row.location]
    points.append({
        'name': row.location,
        'x': x, 'y': y,
        'ratio': float(row.avg_actual_occupancy / max(1, row.avg_predicted_occupancy)) if row.avg_predicted_occupancy else 1.0,
        'mae': float(row.mae),
        'high_share': float(row.high_crowd_share),
    })

html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CampusFlow Results</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
body{{font-family:Inter,Arial,sans-serif;margin:0;background:#f6f7fb;color:#172033}} .wrap{{max-width:1100px;margin:auto;padding:28px}}
h1{{margin-bottom:4px}} .sub{{color:#5d6879;margin-top:0}} .cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}
.card{{background:white;border:1px solid #e3e6ed;border-radius:12px;padding:16px;display:flex;flex-direction:column;gap:7px;box-shadow:0 2px 8px rgba(0,0,0,.03)}}
.panel{{background:white;border:1px solid #e3e6ed;border-radius:12px;padding:18px;margin-top:16px}} select{{padding:7px;border-radius:7px}}
.map{{height:360px;position:relative;border-radius:10px;background:linear-gradient(145deg,#f2f5ef,#edf1f7);overflow:hidden}}
.dot{{position:absolute;transform:translate(-50%,-50%);width:18px;height:18px;border-radius:50%;background:#222;border:4px solid white;box-shadow:0 1px 5px #777;cursor:pointer}}
.label{{position:absolute;transform:translate(-50%,16px);font-size:12px;white-space:nowrap}}
.small{{font-size:13px;color:#667085}} table{{border-collapse:collapse;width:100%}} th,td{{text-align:left;padding:9px;border-bottom:1px solid #eee}}
@media(max-width:760px){{.cards{{grid-template-columns:1fr}}}}
</style></head><body><div class="wrap">
<h1>CampusFlow</h1><p class="sub">Context-aware 30-minute crowd forecasting demo</p>
<div class="cards">{cards}</div>
<div class="panel"><h2>Campus view</h2><p class="small">Marker labels show the seven locations in the synthetic campus study. Click a marker to switch the forecast chart.</p><div id="map" class="map"></div></div>
<div class="panel"><h2>Typical hourly pattern</h2><label>Location: <select id="loc"></select></label><div id="chart" style="height:390px"></div></div>
<div class="panel"><h2>Stress periods</h2>{segments.to_html(index=False, classes='tbl', border=0, float_format=lambda x: f'{x:.3f}')}</div>
<p class="small">Bundled results are generated from the deterministic CampusFlow campus simulator; the repository also includes a field-observation workflow and an optional UCI room-occupancy adapter.</p>
</div>
<script>
const hourly={json.dumps(hourly.to_dict(orient='records'))};
const points={json.dumps(points)};
const select=document.getElementById('loc');
[...new Set(hourly.map(d=>d.location))].forEach(n=>{{let o=document.createElement('option');o.value=n;o.textContent=n;select.appendChild(o)}});
function plot(name){{const d=hourly.filter(x=>x.location===name);Plotly.newPlot('chart',[
{{x:d.map(x=>x.hour),y:d.map(x=>x.actual),name:'Observed',mode:'lines+markers'}},
{{x:d.map(x=>x.hour),y:d.map(x=>x.prediction),name:'Forecast',mode:'lines+markers'}}
],{{margin:{{t:20}},xaxis:{{title:'Hour of day'}},yaxis:{{title:'Average people'}},legend:{{orientation:'h'}}}},{{responsive:true}})}}
select.onchange=()=>plot(select.value); plot(select.value);
const map=document.getElementById('map');
points.forEach(p=>{{let dot=document.createElement('div');dot.className='dot';dot.style.left=p.x+'%';dot.style.top=p.y+'%';dot.title=`${{p.name}} | MAE ${{p.mae.toFixed(1)}} | high-crowd share ${{(p.high_share*100).toFixed(1)}}%`;dot.onclick=()=>{{select.value=p.name;plot(p.name)}};map.appendChild(dot);let lab=document.createElement('div');lab.className='label';lab.style.left=p.x+'%';lab.style.top=p.y+'%';lab.textContent=p.name;map.appendChild(lab);}})
</script></body></html>'''
OUT.write_text(html, encoding='utf-8')
print(OUT)
