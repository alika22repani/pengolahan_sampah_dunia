import streamlit as st, plotly.express as px
from sklearn.decomposition import PCA
from pathlib import Path
import pandas as pd, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
d=pd.read_csv(Path(__file__).parent/'data'/'country_level_data_0.csv')
def col(n): return d.get(n, pd.Series(np.nan,index=d.index))
T='waste_treatment_';C='composition_'
tr=d[[c for c in d if c.startswith(T)]]
ok=d[C+'food_organic_waste_percent'].notna() & tr.drop(columns=T+'unaccounted_for_percent').notna().any(axis=1)
X=pd.DataFrame({
'kg':d.total_msw_total_msw_generated_tons_year*1000/d.population_population_number_of_people/365,
'org':d[[C+'food_organic_waste_percent',C+'yard_garden_green_waste_percent']].sum(axis=1,min_count=1),
'dry':d[[C+x+'_percent' for x in ['paper_cardboard','plastic','metal','glass']]].sum(axis=1,min_count=1),
'daur':d[[T+x+'_percent' for x in ['recycling','compost','anaerobic_digestion']]].fillna(0).sum(axis=1),
'bakar':d[T+'incineration_percent'].fillna(0),
'urug':d[[T+x+'_percent' for x in ['landfill_unspecified','controlled_landfill','sanitary_landfill_landfill_gas_system']]].fillna(0).sum(axis=1),
'buang':d[T+'open_dump_percent'].fillna(0)})[ok]
X=X.fillna(X.median())
X['kg']=X.kg.clip(upper=X.kg.quantile(.99))
Z=StandardScaler().fit_transform(X)

st.set_page_config("Peta Sampah Dunia", "♻️", layout="wide")
labels=KMeans(3,random_state=42,n_init=20).fit_predict(Z)
prof=X.groupby(labels).mean()
nama={prof.daur.idxmax():"Pengolah Maju",prof.buang.idxmax():"Pembuangan Terbuka"}
for i in range(3): nama.setdefault(i,"Bergantung Landfill")
h=X.assign(negara=d.country_name[ok].fillna(d.iso3c[ok]),iso=d.iso3c[ok],cluster=pd.Series(labels,index=X.index).map(nama))
warna={"Pengolah Maju":"#1B8A5A","Bergantung Landfill":"#D99A00","Pembuangan Terbuka":"#C8432B"}
info={"Pengolah Maju":("Sampah per orang paling banyak, tetapi banyak didaur ulang, dikompos, atau dibakar.","Kurangi timbulan lewat tanggung jawab produsen dan guna ulang."),
"Bergantung Landfill":("Sebagian besar sampah berakhir di tempat pemrosesan akhir (TPA).","Pilah dari sumber, bangun fasilitas kompos dan daur ulang."),
"Pembuangan Terbuka":("Banyak sampah dibuang di lahan terbuka, dengan porsi organik tinggi.","Perluas pengumpulan, tutup bertahap open dump, komposkan organik.")}
label={"kg":"Sampah (kg/orang/hari)","org":"Organik (%)","dry":"Kertas, plastik, logam, kaca (%)","daur":"Daur ulang dan kompos (%)","bakar":"Insinerasi (%)","urug":"Landfill (%)","buang":"Pembuangan terbuka (%)"}

st.title("Ke mana sampah dunia pergi?")
st.write(f"{len(h)} negara dikelompokkan dengan K-Means menurut cara mereka menghasilkan dan mengolah sampah.")
for c,(n,(ciri,aksi)) in zip(st.columns(3),info.items()):
    c.markdown(f"<div style='border-top:8px solid {warna[n]};padding-top:8px'><h3>{n}</h3><b>{(h.cluster==n).sum()} negara</b><p>{ciri}</p></div>",unsafe_allow_html=True)
    c.caption("Saran: "+aksi)
t1,t2,t3,t4=st.tabs(["Peta","Karakteristik","Cari negara","Cara analisis"])
with t1:
    f=px.choropleth(h,locations="iso",color="cluster",hover_name="negara",color_discrete_map=warna,projection="natural earth")
    f.update_layout(margin=dict(l=0,r=0,t=0,b=0),height=520,legend=dict(orientation="h",title=""))
    st.plotly_chart(f,use_container_width=True)
    st.caption("Negara tanpa warna tidak punya data yang cukup atau tidak tergambar pada peta.")
with t2:
    k=st.selectbox("Bandingkan indikator",list(label),index=3,format_func=label.get)
    m=h.groupby("cluster")[k].mean().reset_index()
    st.plotly_chart(px.bar(m,x=k,y="cluster",color="cluster",color_discrete_map=warna,orientation="h",labels={k:label[k],"cluster":""},text_auto=".1f").update_layout(showlegend=False,height=300),use_container_width=True)
    st.dataframe(h.groupby("cluster")[list(label)].mean().rename(columns=label).T.round(1),use_container_width=True)
with t3:
    n=st.selectbox("Negara",sorted(h.negara),index=sorted(h.negara).index("Indonesia"))
    r=h[h.negara==n].iloc[0]
    st.subheader(f"{n}: {r.cluster}")
    st.write("Saran kelompok: "+info[r.cluster][1])
    rata=h[h.cluster==r.cluster][list(label)].mean()
    st.dataframe(pd.DataFrame({n:r[list(label)].astype(float),"Rata-rata kelompok":rata,"Rata-rata semua":h[list(label)].mean()}).rename(index=label).round(1),use_container_width=True)
    st.caption("Sebagian nilai kosong diisi median atau 0 saat preprocessing.")
    st.download_button("Unduh hasil (CSV)",h.to_csv(index=False),"hasil_cluster.csv")
with t4:
    p=PCA(2); P=p.fit_transform(Z)
    st.plotly_chart(px.scatter(h,x=P[:,0],y=P[:,1],color="cluster",hover_name="negara",color_discrete_map=warna,labels={"x":"PC1","y":"PC2"}),use_container_width=True)
    st.caption(f"Dua komponen PCA menjelaskan {p.explained_variance_ratio_.sum():.0%} variasi data.")
    W=[KMeans(i,random_state=42,n_init=20).fit(Z).inertia_ for i in range(1,11)]
    st.plotly_chart(px.line(x=list(range(1,11)),y=W,markers=True,labels={"x":"Jumlah cluster (k)","y":"WCSS"},title="Elbow method"),use_container_width=True)
    st.write("Sumber: World Bank, What a Waste 2.0 (CC BY 4.0). Tahun data berbeda antarnegara.")
