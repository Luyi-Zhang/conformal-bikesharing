"""Development-only descriptive analysis, with dependency-free SVG figures."""
from __future__ import annotations
import csv
import json
import math
import statistics as st
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path
from xml.sax.saxutils import escape
from src.data_cleaning import write_csv

BLUE='#2563eb'; ORANGE='#ea580c'; GREEN='#059669'; GREY='#64748b'
SEASONS={0:'Spring',1:'Summer',2:'Autumn',3:'Winter'}
WEATHER={1:'Clear',2:'Scattered clouds',3:'Broken clouds',4:'Cloudy',7:'Rain',10:'Thunderstorm',26:'Snow',94:'Freezing fog'}

def quant(v,p):
    v=sorted(v)
    if not v:return None
    x=(len(v)-1)*p; lo=int(x); hi=min(lo+1,len(v)-1)
    return v[lo]+(v[hi]-v[lo])*(x-lo)

def stats(v):
    v=[x for x in v if x is not None]
    if not v:return dict(n=0,mean=None,median=None,sd=None,min=None,max=None,q01=None,q05=None,q25=None,q75=None,q95=None,q99=None,iqr=None,skew=None,zero_fraction=None)
    mean=st.mean(v); sd=st.stdev(v) if len(v)>1 else 0
    return dict(n=len(v),mean=mean,median=st.median(v),sd=sd,min=min(v),max=max(v),q01=quant(v,.01),q05=quant(v,.05),q25=quant(v,.25),q75=quant(v,.75),q95=quant(v,.95),q99=quant(v,.99),iqr=quant(v,.75)-quant(v,.25),skew=(sum(((x-mean)/sd)**3 for x in v)/len(v)) if sd else 0,zero_fraction=sum(x==0 for x in v)/len(v))

def pearson(pairs):
    pairs=list(pairs)
    if len(pairs)<3:return None
    a,b=zip(*pairs);am=st.mean(a);bm=st.mean(b)
    aa=sum((x-am)**2 for x in a);bb=sum((x-bm)**2 for x in b)
    return sum((x-am)*(y-bm) for x,y in pairs)/math.sqrt(aa*bb) if aa and bb else None

def ks_distance(a,b):
    a=sorted(a);b=sorted(b)
    if not a or not b:return None
    i=j=0; best=0
    for x in sorted(set(a+b)):
        while i<len(a) and a[i]<=x:i+=1
        while j<len(b) and b[j]<=x:j+=1
        best=max(best,abs(i/len(a)-j/len(b)))
    return best

def svg(path,title,xlabel,ylabel,series,kind='line',xticks=None,notes=''):
    """SVG is vector-native; no rasterization or hidden plotting dependency."""
    W,H=1100,650; L,R,T,B=105,40,85,105
    allpoints=[(x,y) for _,points,_ in series for x,y in points if x is not None and y is not None and math.isfinite(x) and math.isfinite(y)]
    if not allpoints:return
    xs=[p[0] for p in allpoints];ys=[p[1] for p in allpoints]
    xmin,xmax=min(xs),max(xs); ymin=min(0,min(ys)) if kind!='scatter' else min(ys);ymax=max(ys)
    if xmax==xmin:xmax=xmin+1
    if ymax==ymin:ymax=ymin+1
    pad=(ymax-ymin)*.06;ymax+=pad;ymin-=pad if ymin<0 else 0
    X=lambda x:L+(x-xmin)/(xmax-xmin)*(W-L-R)
    Y=lambda y:H-B-(y-ymin)/(ymax-ymin)*(H-T-B)
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="white"/>',f'<text x="{W/2}" y="35" text-anchor="middle" font-family="Arial" font-size="23" font-weight="bold">{escape(title)}</text>',f'<text x="{W/2}" y="61" text-anchor="middle" font-family="Arial" font-size="14" fill="{GREY}">{escape(notes)}</text>']
    for i in range(6):
        v=ymin+(ymax-ymin)*i/5;y=Y(v)
        out.append(f'<line x1="{L}" y1="{y:.2f}" x2="{W-R}" y2="{y:.2f}" stroke="#e2e8f0"/><text x="{L-10}" y="{y+5:.2f}" text-anchor="end" font-family="Arial" font-size="12">{v:,.0f}</text>')
    out.extend([f'<line x1="{L}" y1="{T}" x2="{L}" y2="{H-B}" stroke="#334155"/>',f'<line x1="{L}" y1="{H-B}" x2="{W-R}" y2="{H-B}" stroke="#334155"/>'])
    ticks=xticks or [(xmin+(xmax-xmin)*i/6,f'{xmin+(xmax-xmin)*i/6:.0f}') for i in range(7)]
    for x,label in ticks:
        if xmin<=x<=xmax:out.append(f'<text x="{X(x):.2f}" y="{H-B+23}" text-anchor="middle" font-family="Arial" font-size="12">{escape(str(label))}</text>')
    out.extend([f'<text x="{W/2}" y="{H-25}" text-anchor="middle" font-family="Arial" font-size="16">{escape(xlabel)}</text>',f'<text transform="translate(24,{H/2}) rotate(-90)" text-anchor="middle" font-family="Arial" font-size="16">{escape(ylabel)}</text>'])
    for idx,(name,points,color) in enumerate(series):
        points=[(x,y) for x,y in points if x is not None and y is not None and math.isfinite(x) and math.isfinite(y)]
        if kind=='bar':
            width=max(3,(W-L-R)/(max(1,len(points))*max(1,len(series)))*.7)
            for x,y in points:out.append(f'<rect x="{X(x)-width/2+idx*width/len(series):.2f}" y="{Y(y):.2f}" width="{width/len(series):.2f}" height="{max(0,Y(0)-Y(y)):.2f}" fill="{color}" opacity=".75"/>')
        elif kind=='scatter':
            stride=max(1,len(points)//3000)
            for x,y in points[::stride]:out.append(f'<circle cx="{X(x):.2f}" cy="{Y(y):.2f}" r="2" fill="{color}" opacity=".18"/>')
        else:
            coords=' '.join(f'{X(x):.2f},{Y(y):.2f}' for x,y in sorted(points))
            out.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.4"/>')
        out.append(f'<rect x="{L+idx*235}" y="{H-65}" width="14" height="14" fill="{color}"/><text x="{L+20+idx*235}" y="{H-53}" font-family="Arial" font-size="13">{escape(name)}</text>')
    out.append('</svg>');Path(path).write_text(''.join(out),encoding='utf-8')

def ecdf(v):
    a=sorted(v);return [(x,(i+1)/len(a)) for i,x in enumerate(a)]

def run(items,root):
    root=Path(root);res=root/'results/eda';fig=root/'figures/eda';fig.mkdir(parents=True,exist_ok=True)
    dev=[x for x in items if x['partition']=='development']; assert dev and all(x['dt']<__import__('src.data_cleaning',fromlist=['START_CAL']).START_CAL for x in dev)
    y=[x['cnt'] for x in dev if x['cnt'] is not None]
    descriptive={col:stats([x[col] for x in dev]) for col in ('cnt','t1','t2','hum','wind_speed')}
    (res/'descriptive_statistics.json').write_text(json.dumps(descriptive,indent=2)+'\n')
    group_rows=[]
    for col in ('weather_code','season','is_weekend','is_holiday'):
        for category in sorted({x[col] for x in dev if x[col] is not None}):
            vals=[x['cnt'] for x in dev if x[col]==category and x['cnt'] is not None]
            group_rows.append(dict(variable=col,category=int(category),label=(WEATHER.get(int(category),'Unknown') if col=='weather_code' else SEASONS.get(int(category),'Unknown') if col=='season' else str(int(category))),share=len(vals)/len(dev),**stats(vals)))
    write_csv(res/'category_statistics.csv',['variable','category','label','share']+list(stats(y)),group_rows)
    svg(fig/'01_demand_distribution.svg','Hourly demand distribution','Bike-share starts per recorded hour','Observed hours', [('Development',[(50+i*100,sum(50+i*100<=v<150+i*100 for v in y)) for i in range(85)],BLUE)],'bar',notes=f'Development only | n={len(y):,} | fixed bins of 100')
    svg(fig/'02_numeric_features.svg','Temperature feature quantiles','Percentile of observed hours','Temperature (°C)',[(col,[(i,quant([x[col] for x in dev if x[col] is not None],i/100)) for i in range(0,101,5)],color) for col,color in [('t1',BLUE),('t2',ORANGE)]],notes='Development only | humidity and wind distributions in descriptive_statistics.json')
    # Daily mean avoids conflating missing hours with zero-demand hours.
    days=defaultdict(list)
    for x in dev:days[x['date']].append(x['cnt'])
    daily=sorted((day,st.mean(v),len(v)) for day,v in days.items())
    write_csv(res/'daily_completeness.csv',['date','mean_demand','observed_hours'],[dict(date=d,mean_demand=m,observed_hours=n) for d,m,n in daily])
    svg(fig/'03_demand_time_series.svg','Daily mean hourly demand','Days since first observation','Bike-share starts per observed hour',[('Daily mean',[(i,v) for i,(_,v,_) in enumerate(daily)],BLUE)],notes='Development only | daily mean; incomplete days retained with count in daily_completeness.csv')
    hourly=[]
    for h in range(24):
        v=[x['cnt'] for x in dev if x['hour']==h]; hourly.append(dict(hour=h,**stats(v)))
    write_csv(res/'hourly_statistics.csv',['hour']+list(stats(y)),hourly)
    svg(fig/'04_hourly_pattern.svg','Demand by recorded hour','Recorded hour (0–23)','Bike-share starts per hour',[('Mean',[(r['hour'],r['mean']) for r in hourly],BLUE),('Median',[(r['hour'],r['median']) for r in hourly],ORANGE)],xticks=[(h,str(h)) for h in range(0,24,3)],notes=f'Development only | n={len(dev):,}; cell counts in hourly_statistics.csv')
    hw=[]
    for weekend in (0,1):
        for h in range(24):
            v=[x['cnt'] for x in dev if x['hour']==h and x['is_weekend']==weekend];hw.append(dict(weekend=weekend,hour=h,**stats(v)))
    write_csv(res/'hour_weekend_statistics.csv',['weekend','hour']+list(stats(y)),hw)
    svg(fig/'05_weekday_weekend.svg','Weekday and weekend demand by hour','Recorded hour (0–23)','Mean bike-share starts per hour',[('Weekday',[(r['hour'],r['mean']) for r in hw if r['weekend']==0],BLUE),('Weekend',[(r['hour'],r['mean']) for r in hw if r['weekend']==1],ORANGE)],xticks=[(h,str(h)) for h in range(0,24,3)],notes='Development only | publisher weekend flag; means and medians in CSV')
    grid=[]
    for d in range(7):
        for h in range(24):
            v=[x['cnt'] for x in dev if x['day_of_week']==d and x['hour']==h];grid.append(dict(day_of_week=d,hour=h,n=len(v),mean=st.mean(v) if v else None))
    write_csv(res/'weekday_hour_statistics.csv',['day_of_week','hour','n','mean'],grid)
    gmax=max(r['mean'] or 0 for r in grid); cells=[]
    for r in grid:
        x0=120+r['hour']*39;y0=75+r['day_of_week']*64;intensity=(r['mean'] or 0)/gmax
        cells.append(f'<rect x="{x0}" y="{y0}" width="37" height="60" fill="rgb({int(245-180*intensity)},{int(250-190*intensity)},255)"/><text x="{x0+18}" y="{y0+25}" text-anchor="middle" font-family="Arial" font-size="11">{(r["mean"] or 0):.0f}</text><text x="{x0+18}" y="{y0+43}" text-anchor="middle" font-family="Arial" font-size="10">n={r["n"]}</text>')
    labels=''.join(f'<text x="{120+h*39+18}" y="63" text-anchor="middle" font-family="Arial" font-size="12">{h}</text>' for h in range(24))+''.join(f'<text x="100" y="{75+d*64+35}" text-anchor="end" font-family="Arial" font-size="13">{["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][d]}</text>' for d in range(7))
    (fig/'06_weekly_heatmap.svg').write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="620"><rect width="100%" height="100%" fill="white"/><text x="550" y="30" text-anchor="middle" font-family="Arial" font-size="23">Weekday × hour mean demand (development only)</text>{labels}{"".join(cells)}<text x="550" y="585" text-anchor="middle" font-family="Arial" font-size="14">Mean starts per observed hour; each cell shows observed n; Monday = 0</text></svg>')
    monthly=[]
    for month in range(1,13):
        v=[x['cnt'] for x in dev if x['month']==month];monthly.append(dict(month=month,**stats(v)))
    write_csv(res/'monthly_statistics.csv',['month']+list(stats(y)),monthly)
    svg(fig/'07_monthly_seasonal_pattern.svg','Monthly demand per observed hour','Recorded month','Bike-share starts per hour',[('Mean',[(r['month'],r['mean']) for r in monthly],BLUE),('Median',[(r['month'],r['median']) for r in monthly],ORANGE)],xticks=[(i,str(i)) for i in range(1,13)],notes='Development only | uneven month/year exposure; observed n in CSV')
    bytime={x['dt']:x['cnt'] for x in dev}; lags=[]
    for k in [1,2,3,6,12,24,48,72,168]:
        pairs=[(v,bytime[t-timedelta(hours=k)]) for t,v in bytime.items() if t-timedelta(hours=k) in bytime]
        lags.append(dict(lag_recorded_hours=k,n_pairs=len(pairs),pearson=pearson(pairs)))
    write_csv(res/'lag_correlations.csv',['lag_recorded_hours','n_pairs','pearson'],lags)
    svg(fig/'08_autocorrelation.svg','Exact-offset demand correlations','Lag in recorded naive hours','Paired Pearson correlation',[('Observed pairs',[(r['lag_recorded_hours'],r['pearson']) for r in lags],BLUE)],notes='Development only | exact timestamp offsets; not an equally spaced ACF')
    weather_rows=[]
    for col in ('t1','t2','hum','wind_speed'):
        pairs=[(x[col],x['cnt']) for x in dev if x[col] is not None and x['cnt'] is not None]
        weather_rows.append(dict(variable=col,n=len(pairs),pearson=pearson(pairs)))
    write_csv(res/'weather_associations.csv',['variable','n','pearson'],weather_rows)
    strata=[]
    for hour in range(24):
        part=[x for x in dev if x['hour']==hour]
        for col in ('t1','hum'):
            pairs=[(x[col],x['cnt']) for x in part if x[col] is not None and x['cnt'] is not None]
            strata.append(dict(hour=hour,variable=col,n=len(pairs),pearson=pearson(pairs)))
    write_csv(res/'weather_hour_strata.csv',['hour','variable','n','pearson'],strata)
    svg(fig/'09_temperature_demand.svg','Temperature and demand association','Temperature (°C)','Bike-share starts per recorded hour',[(col,[(x[col],x['cnt']) for x in dev if x[col] is not None],color) for col,color in [('t1',BLUE),('t2',ORANGE)]],'scatter',notes='Development only | sampled display if >3,000 points per series; full-n statistics in CSV')
    svg(fig/'10_weather_demand.svg','Demand by weather category','Publisher weather code','Mean bike-share starts per recorded hour',[('Mean',[(r['category'],r['mean']) for r in group_rows if r['variable']=='weather_code'],BLUE)],'bar',xticks=[(c,str(c)) for c in sorted(WEATHER)],notes='Development only | all categories retained; group sample sizes in category_statistics.csv')
    svg(fig/'11_humidity_wind_demand.svg','Humidity and demand association','Humidity (%)','Bike-share starts per recorded hour',[('Humidity',[(x['hum'],x['cnt']) for x in dev if x['hum'] is not None],BLUE)],'scatter',notes='Development only | wind-speed association reported separately in weather_associations.csv')
    svg(fig/'15_wind_demand.svg','Wind speed and demand association','Wind speed (km/h)','Bike-share starts per recorded hour',[('Wind speed',[(x['wind_speed'],x['cnt']) for x in dev if x['wind_speed'] is not None],BLUE)],'scatter',notes='Development only | observational association; no causal interpretation')
    svg(fig/'16_humidity_distribution.svg','Humidity and wind feature distributions','Within-feature percentile','Value in native units',[('Humidity (%)',[(i,quant([x['hum'] for x in dev if x['hum'] is not None],i/100)) for i in range(0,101,5)],BLUE),('Wind (km/h)',[(i,quant([x['wind_speed'] for x in dev if x['wind_speed'] is not None],i/100)) for i in range(0,101,5)],ORANGE)],notes='Development only | native units differ; read each curve separately')
    seasons=[(SEASONS[s],[x['cnt'] for x in dev if x['season']==s]) for s in range(4)]
    svg(fig/'12_demand_ecdf_by_season.svg','Demand ECDF by publisher season','Bike-share starts per recorded hour','Cumulative fraction',[(name,ecdf(v),color) for (name,v),color in zip(seasons,[BLUE,ORANGE,GREEN,GREY]) if v],notes='Development only | seasonal composition may differ by year')
    first=dev[0]['dt'];win=defaultdict(list)
    for x in dev:win[(x['dt']-first).days//28].append(x)
    rolling=[]
    for k,part in sorted(win.items()):rolling.append(dict(window=k,start=(first+timedelta(days=28*k)).isoformat(' '),end_exclusive=(first+timedelta(days=28*(k+1))).isoformat(' '),**stats([x['cnt'] for x in part])))
    write_csv(res/'rolling_28d_statistics.csv',['window','start','end_exclusive']+list(stats(y)),rolling)
    svg(fig/'13_rolling_distribution_statistics.svg','Demand across consecutive 28-day windows','Window index from development start','Bike-share starts per recorded hour',[('Median',[(r['window'],r['median']) for r in rolling],BLUE),('95th percentile',[(r['window'],r['q95']) for r in rolling],ORANGE)],notes='Development only | final window may be partial; sample sizes and bounds in CSV')
    last_full=max(k for k,part in win.items() if len(part)>=28*24-24)
    svg(fig/'14_covariate_shift.svg','Temperature distribution across development windows','Actual temperature (°C)','Cumulative fraction',[('First 28 days',ecdf([x['t1'] for x in win[0] if x['t1'] is not None]),BLUE),('Last near-complete window',ecdf([x['t1'] for x in win[last_full] if x['t1'] is not None]),ORANGE)],notes='Development only | near-complete 28-day windows; sample counts in CSV')
    dist=[]
    for col in ('cnt','t1','t2','hum','wind_speed'):
        a=[x[col] for x in win[0] if x[col] is not None];b=[x[col] for x in win[last_full] if x[col] is not None]
        dist.append(dict(variable=col,first_window_n=len(a),last_window_n=len(b),first_median=st.median(a),last_median=st.median(b),first_q95=quant(a,.95),last_q95=quant(b,.95),ks_statistic=ks_distance(a,b),method='Empirical KS distance, descriptive only',window_days=28,comparison_window=last_full))
    write_csv(res/'distribution_summary.csv',list(dist[0]),dist)
    categorical=[]
    for col in ('weather_code','season','is_weekend'):
        a=Counter(x[col] for x in win[0]);b=Counter(x[col] for x in win[last_full]);categories=set(a)|set(b)
        tv=.5*sum(abs(a[z]/len(win[0])-b[z]/len(win[last_full])) for z in categories)
        categorical.append(dict(variable=col,first_n=len(win[0]),comparison_n=len(win[last_full]),total_variation=tv,comparison_window=last_full,method='Empirical total variation; descriptive only'))
    write_csv(res/'categorical_shift.csv',list(categorical[0]),categorical)
    composition=[]
    for key,part in ((0,win[0]),(last_full,win[last_full])):
        for weekend in (0,1):
            v=[x['cnt'] for x in part if x['is_weekend']==weekend]
            composition.append(dict(window=key,weekend=weekend,n=len(v),mean=st.mean(v),median=st.median(v)))
    write_csv(res/'stratified_shift.csv',list(composition[0]),composition)
    metadata=dict(scope='development only',n=len(dev),start=dev[0]['timestamp'],end=dev[-1]['timestamp'],demand=descriptive['cnt'],weather_associations=weather_rows,exact_offset_correlations=lags,windows=len(rolling),figure_format='SVG vector; Python standard library')
    (res/'eda_summary.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return metadata
