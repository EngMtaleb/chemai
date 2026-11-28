import sys
import pdfplumber, re, numpy as np, pandas as pd, collections
pdf=pdfplumber.open(sys.argv[1])  # the supplementary PDF of Stratiev et al., Processes 14 (2026) 110 (CC BY)
num=re.compile(r'^\d+(\.\d+)?$')
rows=[]
for pi,p in enumerate(pdf.pages[:11]):
    W=p.extract_words(use_text_flow=False,keep_blank_chars=False)
    mk={}
    for o in p.curves:
        if o.get('fill') and 3.5<o['width']<7 and 3.5<o['height']<7: mk[(round(o['x0'],1),round(o['top'],1))]=((o['x0']+o['x1'])/2,(o['top']+o['bottom'])/2)
    M=np.array(list(mk.values())) if mk else np.zeros((0,2))
    # titles
    T=[]
    for i,w in enumerate(W):
        if w['text']=='Feed':
            seg=' '.join(x['text'] for x in W[i:i+6]); m=re.match(r'Feed\s*(\d+)\s*/\s*Catalyst\s*(\d+)',seg.replace('/ ',' / ').replace(' /',' / '))
            if m: T.append((w['x0'],w['top'],int(m[1]),int(m[2])))
    for (tx,ty,f,c) in T:
        cx=tx+55
        sel=M[(np.abs(M[:,0]-cx)<150)&(M[:,1]-ty>5)&(M[:,1]-ty<175)] if len(M) else M
        if len(sel)<3: rows.append((pi+1,f,c,None,None,'no markers')); continue
        nw=[w for w in W if num.match(w['text']) and abs((w['x0']+w['x1'])/2-cx)<190 and 0<w['top']-ty<215]
        # x labels: below the markers, the row with most numbers
        below=[w for w in nw if w['top']>sel[:,1].max()+4 and sel[:,0].min()-80<(w['x0']+w['x1'])/2<sel[:,0].max()+70]
        if not below: rows.append((pi+1,f,c,None,None,'no x labels')); continue
        r0=collections.Counter(round(w['top']/3) for w in below).most_common(1)[0][0]
        xl=[w for w in below if abs(round(w['top']/3)-r0)<=0]
        left=[w for w in nw if w['x1']<sel[:,0].min()-2 and w['x1']>sel[:,0].min()-110 and w['top']<min(x['top'] for x in xl)-2]
        c0=collections.Counter(round(w['x1']/4) for w in left).most_common(1)[0][0] if left else None
        yl=[w for w in left if abs(round(w['x1']/4)-c0)<=1] if left else []
        if len(xl)<3 or len(yl)<3: rows.append((pi+1,f,c,None,None,f'labels x{len(xl)} y{len(yl)}')); continue
        def rob(L,pos):
            L=list(L)
            while True:
                a=np.polyfit([pos(w) for w in L],[float(w['text']) for w in L],1); r=np.abs(np.polyval(a,[pos(w) for w in L])-[float(w['text']) for w in L])
                if r.max()<0.002*max(1e-9,max(float(w['text']) for w in L)) or len(L)<=3: return a,L
                L.pop(int(r.argmax()))
        ax,xl=rob(xl,lambda w:(w['x0']+w['x1'])/2); ay,yl=rob(yl,lambda w:(w['top']+w['bottom'])/2)
        ay0=np.polyfit([(w['top']+w['bottom'])/2 for w in yl],[float(w['text']) for w in yl],1)
        rx=np.abs(np.polyval(ax,[(w['x0']+w['x1'])/2 for w in xl])-[float(w['text']) for w in xl]).max(); ry=np.abs(np.polyval(ay,[(w['top']+w['bottom'])/2 for w in yl])-[float(w['text']) for w in yl]).max()
        for x,y in sel[np.argsort(sel[:,0])]: rows.append((pi+1,f,c,float(np.polyval(ax,x)),float(np.polyval(ay,y)),f'{rx:.4f}/{ry:.3f}'))
d=pd.DataFrame(rows,columns=['page','feed','cat','x','yt','note']); d.to_csv('points_raw.csv',index=False)
ok=d.dropna(subset=['x']); g=ok.groupby(['page','feed','cat']); s=g.apply(lambda q: pd.Series(dict(n=len(q),k_fit=(q.x*q.yt).sum()/(q.x**2).sum(),xmin=q.x.min(),xmax=q.x.max(),cal=q.note.iloc[0]))).reset_index()
K={(2,3):36.787,(3,3):36.987,(4,3):23.687,(5,4):20.957,(6,4):17.303,(7,4):17.938,(16,7):24.699,(17,7):29.179,(18,7):23.208,(17,8):13.341,(16,8):12.09,(18,8):15.7,(17,10):27.306,(16,10):30.64,(18,10):27.451,(15,9):60.416,(15,11):78.093,(15,12):104.39,(12,9):60.416,(12,10):104.39,(13,6):40.077,(14,6):39.588,(13,20):69.765,(14,20):51.351,(13,21):84.62,(14,21):76.06,(9,3):65.978,(10,3):62.974,(11,3):67.485,(20,14):74.78,(20,13):56.606,(20,15):71.396,(20,16):57.392,(20,17):47.482,(21,18):60.825,(21,19):57.633,(9,10):120.47,(9,14):53.436}
s['k_print']=[K.get((f,c)) for f,c in zip(s.feed,s.cat)]; s['ratio']=s.k_fit/s.k_print
print(s.round(3).to_string())
