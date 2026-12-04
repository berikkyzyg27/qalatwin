import streamlit as st
import pandas as pd
import folium
from streamlit_folium import st_folium
from html import escape
from engine import CENTER, CATALOG, FEATURES, demo_data, osm_data, train_model, evaluate, scenario, optimize, routes

st.set_page_config(page_title='QalaTwin · Climate Intelligence',page_icon='🌿',layout='wide')
st.markdown('''<style>
.block-container{padding-top:1.6rem;max-width:1440px} .hero{border-radius:20px;padding:30px;background:linear-gradient(115deg,#123b36,#176b5c);color:white;margin-bottom:20px}.hero h1{font-size:clamp(2rem,5vw,3.6rem);margin:0;color:white;letter-spacing:-2px}.hero p{margin:8px 0 0;color:#d1f3e9}.hero small{letter-spacing:2px;color:#a7e4d5} [data-testid="stMetric"]{border:1px solid #adc4bc55;border-radius:14px;padding:14px;background:#789a8e0b} [data-testid="stMetricValue"]{font-size:1.8rem} .stTabs [data-baseweb="tab"]{font-weight:600} </style>''',unsafe_allow_html=True)
@st.cache_resource
def model_cached(): return train_model()
@st.cache_data(ttl=86400,show_spinner=False)
def load_osm(): return osm_data()
@st.cache_data(show_spinner=False)
def load_demo(): return demo_data()
model,mae=model_cached()
with st.sidebar:
    st.title('QalaTwin')
    st.caption('INNOFEST QYZYLORDA · 2026')
    mode=st.radio('Источник данных',['Демо · стабильный показ','OpenStreetMap · реальные объекты'])
    heat=st.slider('Температура сценария, °C',25,46,39,help='Ручное условие жаркого дня, не текущая погода.')
    st.divider();st.markdown('**Методология**');st.write('Random Forest · 6 500 синтетических примеров. Индекс 0–100 — относительная модельная тепловая нагрузка, не температура и не медицинская оценка.')
    st.caption(f'MAE на синтетической тестовой выборке: {mae:.2f} пункта. Это не точность в реальном городе.')
    st.caption('Модель и маршруты не проверены полевыми измерениями. Не используйте для реальной навигации или решений о безопасности.')
if mode.startswith('OpenStreetMap'):
    try:
        with st.spinner('Загрузка открытых данных OSM…'): z,g,layers=load_osm()
    except Exception as e:
        st.warning(f'Не удалось получить полный набор OSM ({type(e).__name__}). Включён демонстрационный режим.')
        z,g,layers=load_demo()
else: z,g,layers=load_demo()
z=evaluate(z,model,heat)
real=layers['mode']=='osm'
st.markdown('''<div class="hero"><small>CLIMATE INTELLIGENCE / QYZYLORDA</small><h1>QalaTwin</h1><p>Цифровой прототип города, где каждый литр воды и каждый метр тени имеют значение.</p></div>''',unsafe_allow_html=True)
if real: st.info('OSM: реальные геометрии объектов и дорог. Озеленение, тень, индекс, расходы и эффект — модельные приближения; OSM может быть неполным.')
else: st.warning('ДЕМО: подложка реальной карты, но сетка, признаки, приоритеты и маршруты синтетические. Не являются фактическими данными Кызылорды.')

def color(v): return '#157d68' if v<25 else '#83b95f' if v<45 else '#e9b949' if v<60 else '#ee873b' if v<75 else '#b73b43'
def map_base(): return folium.Map(location=CENTER,zoom_start=13,tiles='CartoDB positron',control_scale=True)
def heat_map(df,selected=None,updated=None,objects=False):
    m=map_base(); fg=folium.FeatureGroup(name='Модельный индекс',show=True)
    for k,r in df.iterrows():
        risk=updated['risk'] if updated and k==selected else r.risk
        shade=updated['shade'] if updated and k==selected else r.shade
        folium.Rectangle([[r.south,r.west],[r.north,r.east]],color='#193d37' if k==selected else '#ffffff',weight=3 if k==selected else .8,fill=True,fill_color=color(risk),fill_opacity=.56,tooltip=f'{k} · индекс {risk:.1f} · тень ~{shade:.0%}',popup=f'{k}: индекс {risk:.1f}/100<br>Тень (оценка): {shade:.1%}').add_to(fg)
    fg.add_to(m)
    if objects and real:
        for key,label,col in [('buildings','Здания OSM','#64748b'),('green','Зелёные зоны OSM','#15803d')]:
            group=folium.FeatureGroup(name=label,show=key=='green')
            for coords in layers[key]: folium.Polygon(coords,color=col,weight=.5,fill=True,fill_opacity=.5).add_to(group)
            group.add_to(m)
        group=folium.FeatureGroup(name='Социальные объекты OSM',show=False)
        for lat,lon,name in layers['poi']: folium.CircleMarker((lat,lon),radius=3,color='#2563eb',fill=True,tooltip=escape(name)).add_to(group)
        group.add_to(m)
    folium.LayerControl(collapsed=True).add_to(m);return m

def show_map(m,key,h=470): st_folium(m,key=key,height=h,use_container_width=True,returned_objects=[])
def legend(): st.caption('Индекс: 🟢 0–24 низкий · 🟩 25–44 умеренный · 🟨 45–59 повышенный · 🟠 60–74 высокий · 🔴 75–100 очень высокий')
def zone_select(label,key): return st.selectbox(label,z.index.tolist(),index=int(z.index.get_loc(z.priority.idxmax())),key=key,format_func=lambda k:f'{k} · индекс {z.loc[k,"risk"]:.0f}')
def fmt(v): return f'{v:,.0f}'.replace(',',' ')

a,b,c,d=st.columns(4);a.metric('Зоны пилота',len(z));b.metric('Средний индекс',f'{z.risk.mean():.1f}/100');c.metric('Средняя оценка тени',f'{z.shade.mean():.0%}');d.metric('Зоны ≥ 60',int((z.risk>=60).sum()))
tabs=st.tabs(['01 · Heat Map','02 · CoolRoute','03 · City Simulator','04 · Water Optimizer','05 · Priority Zones','06 · AI & Data'])
with tabs[0]:
    st.subheader('Urban Heat Intelligence'); left,right=st.columns([2,1]);
    with right:
        k=zone_select('Выберите зону','mapzone');r=z.loc[k]
        st.metric('Тепловой индекс',f'{r.risk:.1f}/100');st.metric('Оценка доли тени',f'{r.shade:.1%}');st.metric('Приоритет',f'{r.priority:.1f}/100');st.write(f'Растительность: **{r.green:.1%}** · застройка: **{r.built:.1%}** · дороги: **{r.paved:.1%}**');st.write(f'Социальные объекты: **{int(r.poi)}**')
    with left: show_map(heat_map(z,k,objects=True),'heat');legend()
with tabs[1]:
    st.subheader('CoolRoute · расстояние и модельная нагрузка')
    p,q=st.columns(2);start=p.selectbox('Откуда (центр зоны)',z.index.tolist(),index=10,key='start');end=q.selectbox('Куда (центр зоны)',z.index.tolist(),index=44,key='end')
    if start==end: st.info('Выберите две разные зоны.')
    else:
        short,cool,da,db=routes(g,z,z.loc[start],z.loc[end])
        if short['length']<=0: st.warning('Обе точки привязаны к одному узлу. Выберите другие зоны.')
        else:
            m=map_base();folium.PolyLine(short['coords'],color='#e26c35',weight=7,opacity=.8,tooltip='Кратчайший').add_to(m);folium.PolyLine(cool['coords'],color='#008b72',weight=4,opacity=.95,tooltip='Тепло-ориентированный').add_to(m)
            for pos,label in [(short['coords'][0],'Старт'),(short['coords'][-1],'Финиш')]:folium.Marker(pos,tooltip=label).add_to(m)
            m.fit_bounds(short['coords']+cool['coords']);show_map(m,'route',400)
            st.dataframe(pd.DataFrame([{'Маршрут':label,'Длина, м':round(v['length']),'Нагрузка, усл. м':round(v['exposure'],1),'Средняя тень, %':round(v['shade']*100,1),'Средний индекс':round(v['risk'],1)} for label,v in [('Кратчайший',short),('Тепло-ориентированный',cool)]]),hide_index=True,use_container_width=True)
            reduction=100*(short['exposure']-cool['exposure'])/max(short['exposure'],1e-9);extra=100*(cool['length']-short['length'])/short['length'];u,v=st.columns(2);u.metric('Снижение модельной нагрузки',f'{reduction:.1f}%');v.metric('Дополнительная длина',f'{extra:.1f}%')
            if short['coords']==cool['coords']:st.info('Маршруты совпадают: при этих условиях более выгодная альтернатива не найдена.')
            st.caption(f'Привязка к ближайшим узлам: старт {da:.0f} м, финиш {db:.0f} м; эти отрезки не включены. Стоимость ребра = длина × (0.25 + 0.95 × индекс/100). Условная нагрузка = длина × (0.05 + 0.95 × индекс/100). Не навигатор.')
with tabs[2]:
    st.subheader('City Simulator · Before / After');k=zone_select('Зона изменения','simzone');r=z.loc[k]
    a,b,c=st.columns(3);n=a.slider('Обычные деревья',0,40,10);d=b.slider('Засухоустойчивые деревья',0,40,15);s=c.slider('Навесы',0,25,8)
    out=scenario(r,model,n,d,s);a,b,c,d=st.columns(4);a.metric('Индекс после',f'{out["risk"]:.1f}',f'{-out["reduction"]:+.1f} п.',delta_color='inverse');b.metric('Тень после',f'{out["shade"]:.1%}',f'{100*(out["shade"]-r.shade):+.1f} п.п.');c.metric('Вода / жаркий день',f'{fmt(out["water"])} л');d.metric('Разовые затраты',f'{fmt(out["cost"])} ₸')
    a,b=st.columns(2)
    with a: st.markdown('**BEFORE**');show_map(heat_map(z,k),'before',330)
    with b: st.markdown('**AFTER**');show_map(heat_map(z,k,out),'after',330)
    st.bar_chart(pd.DataFrame({'До':[r.risk,r.shade*100],'После':[out['risk'],out['shade']*100]},index=['Индекс (0–100)','Доля тени (%)']))
    st.caption(f'Дополнительная эффективная тень: {out["extra_shade"]:.0f} м². Учитывается условная площадь пешеходного коридора, 75% эффективности из-за перекрытий и ограничение тени 95%. Деревья рассматриваются на условной стадии зрелости.')
with tabs[3]:
    st.subheader('Water-Smart Optimizer · планирование в условиях ограничений');k=zone_select('Зона оптимизации','optzone');r=z.loc[k];a,b=st.columns(2);budget=a.slider('Бюджет, ₸',0,10000000,3000000,100000);limit=b.slider('Лимит воды, л / жаркий день',0,3000,400,50)
    best=optimize(r,model,budget,limit);baseline=scenario(r,model,min(40,budget//65000),0,0)
    st.markdown('**Рекомендуемый набор по модели**');a,b,c=st.columns(3);a.metric('Обычные деревья',best['normal']);b.metric('Засухоустойчивые',best['drought']);c.metric('Навесы',best['canopies'])
    def record(name,x): return {'Сценарий':name,'Бюджет, ₸':x['cost'],'Вода, л/день':x['water'],'Доп. тень, м²':round(x['extra_shade'],1),'Индекс после':round(x['risk'],1),'В лимитах':'Да' if x['cost']<=budget and x['water']<=limit else 'Нет'}
    comparison=pd.DataFrame([record('Только обычные деревья',baseline),record('Оптимизированная комбинация',best)]);st.dataframe(comparison,hide_index=True,use_container_width=True)
    a,b=st.columns(2);a.metric('Остаток бюджета',f'{fmt(budget-best["cost"])} ₸');b.metric('Остаток воды',f'{fmt(limit-best["water"])} л/день')
    st.caption('Полный перебор целочисленных комбинаций (≤40 деревьев каждого типа, ≤25 навесов). Цель — максимальная дополнительная тень в лимитах; при равенстве — меньше воды, затем меньше затрат. Это алгоритм оптимизации, отдельный от ML. Цены, полив и тень — демонстрационные коэффициенты, не коммерческие предложения.')
    st.dataframe(pd.DataFrame([{'Объект':k,'Цена, ₸':v['cost'],'Вода, л/день':v['water'],'Номинальная тень, м²':v['shade']} for k,v in CATALOG.items()]),hide_index=True,use_container_width=True)
with tabs[4]:
    st.subheader('Priority Zones · куда инвестировать в первую очередь');rank=z.sort_values('priority',ascending=False).head(15);data=rank[['zone','priority','risk','shade','poi']].copy();data.shade*=100;data.columns=['Зона','Приоритет /100','Индекс /100','Тень, %','Социальные объекты'];st.dataframe(data.round(1),hide_index=True,use_container_width=True);st.bar_chart(rank.set_index('zone')['priority']);st.caption('Приоритет = 0.65 × индекс + 20 × (1 − доля тени) + 15 × min(объекты, 5)/5. Это авторская эвристика, не официальное ранжирование.')
    st.download_button('Скачать показатели зон (CSV)',z.to_csv(index=False).encode('utf-8-sig'),'qalatwin_zones.csv','text/csv')
with tabs[5]:
    st.subheader('AI & Data · прозрачность вычислений')
    st.write('Random Forest Regressor обучается при запуске на 6 500 воспроизводимых синтетических примерах. Целевой индекс задан формулой с шумом; 25% примеров отложены для тестирования. Модель выдаёт индекс, а не прогноз °C. Маршруты используют её оценки, сценарии повторно вычисляют индекс после изменения тени.')
    st.metric('MAE · синтетический holdout',f'{mae:.2f} / 100');st.bar_chart(pd.DataFrame({'Важность':model.feature_importances_},index=['Растительность','Застройка','Дороги','Тень','Температура сценария']))
    st.markdown('''**Источники и ограничения**
- Подложка: © OpenStreetMap contributors / CARTO. В режиме OSM: запрос Overpass API, реальные геометрии дорог, зданий и части зелёных зон/социальных объектов в пилотной области ~6×6 км. Площади полигонов приближённо относятся к клетке центра; дороги оцениваются по условной ширине 7 м. Не все объекты OSM учтены.
- Тень — прокси растительности и застройки, а не физическая модель движения солнца. Пешеходная площадь — 2 м × длина дорог (минимум 800 м²). Нет измерений температур, деревьев, полива, стоимости или потоков людей.
- Демо-режим: синтетическая сетка признаков и граф. Не является городскими данными.
- Следующий этап: спутниковые LST/NDVI, проверенные данные полива, измерения на улицах, физическая модель тени, калибровка и независимая валидация ML.

[OpenStreetMap copyright](https://www.openstreetmap.org/copyright) · [Overpass API](https://overpass-api.de/) · [Scikit-learn](https://scikit-learn.org/)''')
st.divider();st.caption('QalaTwin · исследовательский MVP · INNOFEST QYZYLORDA 2026')
