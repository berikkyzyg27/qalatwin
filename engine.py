"""QalaTwin: reproducible pilot model, not a validated climate forecast."""
import math
import numpy as np
import pandas as pd
import networkx as nx
import requests
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

CENTER = (44.846, 65.508)
N = 9
SOUTH, WEST, NORTH, EAST = 44.819, 65.470, 44.873, 65.546
DY, DX = (NORTH-SOUTH)/N, (EAST-WEST)/N
FEATURES = ['green', 'built', 'paved', 'shade', 'heat']
CATALOG = {
    'Обычные деревья': dict(cost=65000, water=45, shade=12),
    'Засухоустойчивые деревья': dict(cost=85000, water=15, shade=9),
    'Теневые навесы': dict(cost=320000, water=0, shade=24),
}

def distance(a, b):
    p1,p2=math.radians(a[0]),math.radians(b[0]); dp=p2-p1; dl=math.radians(b[1]-a[1])
    h=math.sin(dp/2)**2+math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 6371000*2*math.asin(min(1,math.sqrt(h)))

def zone_id(lat, lon):
    r=int(np.clip(math.floor((lat-SOUTH)/DY),0,N-1)); c=int(np.clip(math.floor((lon-WEST)/DX),0,N-1))
    return f'Z{r*N+c+1:02d}'

def zones_base():
    rows=[]
    for r in range(N):
        for c in range(N):
            s,w=SOUTH+r*DY,WEST+c*DX
            area=distance((s,w),(s+DY,w))*distance((s,w),(s,w+DX))
            rows.append(dict(zone=f'Z{r*N+c+1:02d}',row=r,col=c,lat=s+DY/2,lon=w+DX/2, south=s,west=w,north=s+DY,east=w+DX,area=area))
    return pd.DataFrame(rows).set_index('zone',drop=False)

def demo_data():
    z=zones_base(); rng=np.random.default_rng(42)
    r=z.row.to_numpy(); c=z.col.to_numpy()
    core=np.exp(-((r-4)**2+(c-4)**2)/12)
    corridor=np.exp(-((c-2)**2)/1.4)
    z['green']=np.clip(.07+.30*corridor+rng.uniform(0,.14,len(z))-.06*core,.02,.65)
    z['built']=np.clip(.10+.42*core+rng.uniform(0,.13,len(z)),.03,.80)
    z['paved']=np.clip(.12+.35*core+rng.uniform(0,.16,len(z)),.03,.85)
    z['shade']=np.clip(.06+.7*z.green+.13*z.built,.02,.80)
    z['poi']=rng.poisson(.3+1.6*core)
    z['road_m']=rng.uniform(700,2400,len(z))
    g=nx.Graph()
    for _,v in z.iterrows(): g.add_node(v.zone,lat=v.lat,lon=v.lon)
    for r in range(N):
        for c in range(N):
            a=f'Z{r*N+c+1:02d}'
            for dr,dc in [(1,0),(0,1)]:
                if r+dr<N and c+dc<N:
                    b=f'Z{(r+dr)*N+c+dc+1:02d}'
                    g.add_edge(a,b,length=distance((g.nodes[a]['lat'],g.nodes[a]['lon']),(g.nodes[b]['lat'],g.nodes[b]['lon'])))
    return z,g,{'mode':'demo','buildings':[],'green':[],'poi':[]}

def polygon_area(coords):
    if len(coords)<4 or coords[0]!=coords[-1]: return 0.
    p=np.array(coords); y=(p[:,0]-p[0,0])*111195; x=(p[:,1]-p[0,1])*111195*math.cos(math.radians(p[0,0]))
    return abs(float(np.dot(x,np.roll(y,1))-np.dot(y,np.roll(x,1))))/2

def osm_data():
    bbox=f'{SOUTH},{WEST},{NORTH},{EAST}'
    q=f'''[out:json][timeout:35];(
    way["highway"~"^(residential|living_street|service|unclassified|tertiary|secondary|primary|footway|pedestrian|path|steps|track|cycleway)$"]({bbox});
    way["building"]({bbox});
    way["leisure"~"^(park|garden)$"]({bbox});
    way["landuse"~"^(grass|forest|recreation_ground|village_green|orchard)$"]({bbox});
    way["natural"~"^(wood|scrub|grassland)$"]({bbox});
    node["amenity"~"^(school|hospital|clinic|kindergarten)$"]({bbox});
    node["highway"="bus_stop"]({bbox});
    way["amenity"~"^(school|hospital|clinic|kindergarten)$"]({bbox});
    );out geom;'''
    res=requests.post('https://overpass-api.de/api/interpreter',data={'data':q},headers={'User-Agent':'QalaTwin educational climate pilot/1.0'},timeout=45)
    res.raise_for_status(); payload=res.json()
    if payload.get('remark'): raise RuntimeError('Overpass вернул неполные данные')
    z=zones_base(); z['building_m2']=0.; z['green_m2']=0.; z['road_m']=0.; z['poi']=0
    g=nx.Graph(); layers={'mode':'osm','buildings':[],'green':[],'poi':[]}
    for el in payload.get('elements',[]):
        t=el.get('tags',{}); geo=el.get('geometry',[]); coords=[(p['lat'],p['lon']) for p in geo if p and 'lat' in p]
        if el['type']=='node': coords=[(el['lat'],el['lon'])]
        if not coords: continue
        lat,lon=np.mean(coords,axis=0); k=zone_id(lat,lon)
        if 'highway' in t and el['type']=='way' and t.get('foot') not in ('no','private') and (t.get('access') not in ('no','private') or t.get('foot') in ('yes','designated','permissive')):
            ids=el.get('nodes',[])
            if len(ids)==len(coords):
                for i in range(len(ids)-1):
                    a,b=ids[i:i+2]; p1,p2=coords[i:i+2]; length=distance(p1,p2)
                    if length<=0: continue
                    g.add_node(a,lat=p1[0],lon=p1[1]);g.add_node(b,lat=p2[0],lon=p2[1]);g.add_edge(a,b,length=length)
                    k2=zone_id((p1[0]+p2[0])/2,(p1[1]+p2[1])/2);z.loc[k2,'road_m']+=length
        if 'building' in t:
            area=polygon_area(coords);z.loc[k,'building_m2']+=area
            if area: layers['buildings'].append(coords)
        if t.get('leisure') in ('park','garden') or t.get('landuse') in ('grass','forest','recreation_ground','village_green','orchard') or t.get('natural') in ('wood','scrub','grassland'):
            area=polygon_area(coords);z.loc[k,'green_m2']+=area
            if area: layers['green'].append(coords)
        if t.get('amenity') in ('school','hospital','clinic','kindergarten') or t.get('highway')=='bus_stop':
            z.loc[k,'poi']+=1; layers['poi'].append((float(lat),float(lon),t.get('name') or t.get('amenity') or 'bus_stop'))
    if g.number_of_nodes()<20 or not layers['buildings']: raise RuntimeError('Недостаточно объектов OSM')
    g=g.subgraph(max(nx.connected_components(g),key=len)).copy()
    z['green']=(z.green_m2/z.area).clip(0,.85);z['built']=(z.building_m2/z.area).clip(0,.85)
    z['paved']=(z.road_m*7/z.area).clip(0,.85)
    z['shade']=(.04+.7*z.green+.13*z.built).clip(.02,.80)
    return z,g,layers

def train_model():
    rng=np.random.default_rng(2026); n=6500
    X=pd.DataFrame({'green':rng.uniform(0,.85,n),'built':rng.uniform(0,.85,n),'paved':rng.uniform(0,.85,n),'shade':rng.uniform(0,.9,n),'heat':rng.uniform(25,46,n)})
    # Synthetic teacher rule. Risk is dimensionless, not measured temperature or health risk.
    y=np.clip(35+1.65*(X.heat-30)+29*X.paved+18*X.built-34*X.green-47*X.shade+rng.normal(0,2,n),0,100)
    a,b,c,d=train_test_split(X,y,test_size=.25,random_state=42)
    model=RandomForestRegressor(n_estimators=100,max_depth=11,min_samples_leaf=4,random_state=42,n_jobs=2).fit(a,c)
    return model,float(mean_absolute_error(d,model.predict(b)))

def evaluate(z,model,heat):
    z=z.copy();z['heat']=heat;z['risk']=model.predict(z[FEATURES]);z['priority']=(.65*z.risk+20*(1-z.shade)+15*(z.poi.clip(0,5)/5)).clip(0,100)
    # Pedestrian corridor area proxy, not surveyed sidewalk area.
    z['walk_area']=(z.road_m*2).clip(lower=800)
    return z

def scenario(row,model,normal=0,drought=0,canopies=0):
    counts=[int(normal),int(drought),int(canopies)]
    cost=sum(n*v['cost'] for n,v in zip(counts,CATALOG.values()));water=sum(n*v['water'] for n,v in zip(counts,CATALOG.values())); raw=sum(n*v['shade'] for n,v in zip(counts,CATALOG.values()))
    after=row.copy(); extra=min(raw*.75,max(0,(.95-row.shade)*row.walk_area));after['shade']=min(.95,row.shade+extra/row.walk_area)
    # Shade effect only; tree maturity and overlap represented by illustrative coefficients.
    after['risk']=float(model.predict(pd.DataFrame([after[FEATURES].to_dict()],columns=FEATURES))[0]);after['priority']=.65*after.risk+20*(1-after.shade)+15*min(row.poi,5)/5
    return {'normal':counts[0],'drought':counts[1],'canopies':counts[2],'cost':cost,'water':water,'extra_shade':extra,'shade':float(after.shade),'risk':float(after.risk),'reduction':float(row.risk-after.risk),'priority':float(after.priority)}

def optimize(row,model,budget,water_limit):
    # Exhaustive finite integer search. Optimize effective shade, then water, then cost.
    # ML predictions are calculated for the winner, avoiding thousands of model calls.
    best=(-1,0,0); winner=(0,0,0)
    cap=max(0,(.95-row.shade)*row.walk_area)
    for a in range(min(40,budget//65000,water_limit//45)+1):
        for b in range(min(40,(budget-a*65000)//85000,(water_limit-a*45)//15)+1):
            max_c=min(25,(budget-a*65000-b*85000)//320000)
            for c in range(max_c+1):
                cost=a*65000+b*85000+c*320000; water=a*45+b*15
                key=(min(.75*(12*a+9*b+24*c),cap),-water,-cost)
                if key>best: best=key;winner=(a,b,c)
    return scenario(row,model,*winner)

def nearest_node(g,lat,lon):
    n=min(g.nodes,key=lambda k: (g.nodes[k]['lat']-lat)**2+((g.nodes[k]['lon']-lon)*math.cos(math.radians(lat)))**2)
    return n,distance((lat,lon),(g.nodes[n]['lat'],g.nodes[n]['lon']))

def routes(g,z,start,end):
    g=g.copy()
    for a,b,d in g.edges(data=True):
        p,q=g.nodes[a],g.nodes[b]; k=zone_id((p['lat']+q['lat'])/2,(p['lon']+q['lon'])/2)
        r=z.loc[k];d['risk']=float(r.risk);d['shade']=float(r.shade);d['exposure']=d['length']*(.05+.95*d['risk']/100);d['cool']=d['length']*.20+d['exposure']
    a,da=nearest_node(g,start.lat,start.lon);b,db=nearest_node(g,end.lat,end.lon)
    def result(path):
        edges=[g[u][v] for u,v in zip(path,path[1:])]; l=sum(e['length'] for e in edges)
        return {'coords':[(g.nodes[k]['lat'],g.nodes[k]['lon']) for k in path],'length':l,'exposure':sum(e['exposure'] for e in edges),'shade':sum(e['shade']*e['length'] for e in edges)/max(l,1),'risk':sum(e['risk']*e['length'] for e in edges)/max(l,1)}
    return result(nx.shortest_path(g,a,b,weight='length')),result(nx.shortest_path(g,a,b,weight='cool')),da,db
