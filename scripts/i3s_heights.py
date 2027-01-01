"""Read official building heights for the pilot area from the NLSC I3S service (local only).

Run:  .venv/bin/python -I scripts/i3s_heights.py [NODE_ID ...]   (default 406 801: together they cover P1)
Several nodes are merged into one result; a building that is in two nodes (same BUILD_ID) counts once.
Service: https://i3s.nlsc.gov.tw/building/i3s/SceneServer/layers/35  (New Taipei per-building, free, no application;
see NLSC 3dmaps 'interface service' page). Be polite: one request at a time, >=1 s gap, the server needs 20-75 s per call.
Writes (git-ignored): data/local/p1/official_node*.json, local/official_heights_i3s.csv, local/official_heights_i3s_report.json
BUILD_H is NLSC's LOD1 estimate (H_SOURCE/H_EXTRAC are 0), about 3.27 m per floor: not ground truth.
Needs data/raw/p1/i3s/layer_meta.json (layer metadata) and local/pilot_center.json.  Do not run 03:50-04:20.
"""
import sys, json, math, os, struct, time, gzip, urllib.request, urllib.error, csv, datetime
ROOT=__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
sys.path.insert(0,ROOT+'/scripts/pilot')
from common import crs
from shapely.geometry import shape, Point
from shapely.strtree import STRtree
R=ROOT+'/'
BASE='https://i3s.nlsc.gov.tw/building/i3s/SceneServer/layers/35'
CACHE=R+'data/raw/p1/i3s/'; NODES=[int(a) for a in sys.argv[1:]] or [406,801]
meta=json.load(open(CACHE+'layer_meta.json'))  # saved copy of GET <layer>?f=json (gunzipped)
keys={a['name']:a for a in meta['attributeStorageInfo']}
def get(path):
    f=CACHE+path.strip('/').replace('/','_')
    if os.path.exists(f): return open(f,'rb').read()
    for attempt in range(4):
        time.sleep(1.0)
        req=urllib.request.Request(BASE+path,headers={'User-Agent':'gis-fetch/1.0','Accept-Encoding':'gzip'})
        try:
            with urllib.request.urlopen(req,timeout=120) as r: b=r.read()
            if b[:2]==b'\x1f\x8b': b=gzip.decompress(b)
            open(f+'.part','wb').write(b); os.replace(f+'.part',f); return b
        except (urllib.error.HTTPError,urllib.error.URLError,TimeoutError) as e:
            time.sleep(10*(attempt+1))
    raise RuntimeError(path)
def attr(node,name):
    a=keys[name]; b=get(f"/nodes/{node}/attributes/{a['key']}/0"); cnt=struct.unpack_from('<I',b,0)[0]
    if a['attributeValues']['valueType'] in ('Oid32','UInt32'): return list(struct.unpack_from(f'<{cnt}I',b,4))
    lens=struct.unpack_from(f'<{cnt}I',b,8); off=8+4*cnt; out=[]
    for L in lens: out.append(b[off:off+L].decode('utf8').rstrip('\0')); off+=L
    return out
cols=['BUILD_ID','BUILD_H','BUILD_NO','CENT_E_97','CENT_N_97','MDATE']
D={k:[] for k in cols}; seen=set()
for node in NODES:
    d={k:attr(node,k) for k in cols}
    if len({len(v) for v in d.values()})!=1: raise RuntimeError(f'node {node}: attribute lengths differ')
    with open(R+f'data/local/p1/official_node{node}.json','w') as f: json.dump(d,f,ensure_ascii=False)
    for j,b in enumerate(d['BUILD_ID']):
        if b and b in seen: continue
        seen.add(b)
        for k in cols: D[k].append(d[k][j])
n=len(D['BUILD_ID'])
c=crs.load_center(R+'local/pilot_center.json'); ox,oy=crs.frame_origin(c)
B=json.load(open(R+'data/local/p1/layers/refined/buildings.geojson'))['features']
geoms=[shape(f['geometry']) for f in B]; ids=[f['properties']['building_id'] for f in B]
tree=STRtree(geoms)
matched={}; unmatched=0
for j in range(n):
    try: p=Point(float(D['CENT_E_97'][j])-ox,float(D['CENT_N_97'][j])-oy); h=float(D['BUILD_H'][j])
    except ValueError: continue
    hit=[i for i in tree.query(p) if geoms[i].contains(p)]
    if not hit:
        near=tree.nearest(p)
        if geoms[near].distance(p)<=2.0: hit=[near]
    if not hit: unmatched+=1; continue
    matched.setdefault(hit[0],[]).append((j,h))
rows=[]; dup=0
for i,lst in matched.items():
    if len(lst)>1: dup+=1; continue
    j,h=lst[0]; rows.append((ids[i],h,D['BUILD_NO'][j],i))
today=datetime.date.today().isoformat()
with open(R+'local/official_heights_i3s.csv','w',newline='',encoding='utf8') as f:
    w=csv.writer(f); w.writerow(['building_id','height_m','read_on','floors','note'])
    for bid,h,no,i in rows: w.writerow([bid,h,today,no if no.isdigit() and 0<int(no)<=110 else '','i3s layer35 BUILD_H'])
diffs=[]
for bid,h,no,i in rows:
    ours=B[i]['properties'].get('height')
    if ours: diffs.append(h-ours)
diffs.sort()
rep={'nodes':NODES,'official_features':n,'matched_unique':len(rows),'ours_total':len(B),'official_without_match':unmatched,'ours_with_multiple_official':dup,
'diff_official_minus_ours_m':{'n':len(diffs),'mean':round(sum(diffs)/len(diffs),2),'median':round(diffs[len(diffs)//2],2),'p10':round(diffs[len(diffs)//10],2),'p90':round(diffs[9*len(diffs)//10],2)}}
json.dump(rep,open(R+'local/official_heights_i3s_report.json','w'),ensure_ascii=False,indent=1)
print(json.dumps(rep,ensure_ascii=False))
