"""Build two offline comparisons from the original final fields. No ML steps or trajectory recursion.
AI use: OpenAI Codex assisted with video design, rendering and verification.
"""
from pathlib import Path
import csv, json, shutil, subprocess, sys, os
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import contourpy

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'artifacts'/'hw2_005'
B=DATA/'study30'
MEDIA=ROOT/'docs'/'media'
OUT=B/'time_comparison'
SEED=17
T=np.arange(201)/20
SIZE=(1920,1080)
FONT=Path(os.environ.get('WINDIR',r'C:\Windows'))/'Fonts'
INK='#102f44'; MUTED='#4b6476'; BG='#f1f5f5'; BORDER='#d2dfe2'
GREEN='#00766b'; AMBER='#ad5115'; FV='#142f45'
COL={'fvm':FV,'mlp':'#2463b4','physics':'#ca541c','hybrid':GREEN,
     'strong_w10':'#2463b4','box':'#ca541c'}
COLS=dict(models=('fvm','mlp','physics','hybrid'),residuals=('fvm','strong_w10','hybrid','box'))
HEAD=dict(models='학습 조건에 따른 액막 두께 변화',residuals='PDE 가중치와 잔차 형식에 따른 차이')
# All maps use this signed physical scale. The upper stop covers the slight overshoot at t=0.
LIM=(-2.,4.1)
STOPS=[(-2.,'#ec5086'),(-1.,'#aa3887'),(-.4,'#5d2d6a'),(-.12,'#302048'),
       (0.,'#091c32'),(.17,'#153c5c'),(.5,'#086c8d'),(1.,'#0da5a9'),
       (1.65,'#58d4b4'),(2.25,'#c2e67f'),(3.,'#ffda62'),(4.1,'#ff843c')]
LABELS={'fvm':('수치해  ·  FVM','유한체적법'),
        'mlp':('Data','관측 10%'),
        'physics':('PDE + IC + BC','관측 없음  ·  강형 λ = 1'),
        'hybrid':('Data + PDE + IC + BC','관측 10%    ·    강형 λ = 1'),
        'strong_w10':('강형 PDE    λ = 0.1','Data + PDE + IC + BC'),
        'box':('적분형 PDE    λ = 1','Data + PDE + IC + BC')}
X=[54,514,974,1434]
MAP=432
TOP=226
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
@lru_cache(None)
def font(px,bold=False,digits=False):
    family=('segoeuib' if bold else 'segoeui') if digits else ('malgunbd' if bold else 'malgun')
    return ImageFont.truetype(str(FONT/(family+'.ttf')),px)
def text(d,x,y,s,size=22,color=INK,bold=False,anchor='lm',digits=False):
    d.text((x,y),s,font=font(size,bold,digits),anchor=anchor,fill=color)
def center(d,x,y,s,size=22,color=INK,bold=False):
    text(d,x,y,s,size,color,bold,'mm')
def rgb(c):return tuple(bytes.fromhex(c[1:]))
def fade(c,f=.22):
    return tuple(int(255+(v-255)*f) for v in rgb(c))
def palette(stops):
    keys=np.array([x for x,_ in stops])
    values=np.array([rgb(c) for _,c in stops])
    return np.array([np.interp(np.linspace(keys[0],keys[-1],8192),keys,vs) for vs in values.T]).T.round().astype('uint8')
LUT=palette(STOPS)
def colored(v,limits=LIM,lut=LUT):
    lo,hi=limits
    return lut[np.rint((np.clip(v,lo,hi)-lo)*(len(lut)-1)/(hi-lo)).astype('int32')]
def load_fields():
    with np.load(DATA/'reference.npz') as ref:
        np.testing.assert_array_equal(ref['times_s'],T)
        np.testing.assert_allclose((ref['H'],ref['L']),(.004,.2))
        values={'fvm':ref['frames'].astype(float)*1000*float(ref['H'])}
    ref=values['fvm']
    assert ref.shape==(201,96,96)
    err={}
    cases=read(B/'manifest.json')+read(B/'weights'/'manifest.json')
    for name in list(COL)[1:]:
        pc=0 if name=='physics' else 10
        match={Path(i['path']) for i in cases if i['group']==name and i['percent']==pc and i['seed']==SEED}
        root,=match
        cfg=read(root/'config.json')
        assert (cfg['seed'],cfg['updates'],cfg['labels'],cfg['activation'])==(SEED,30000,560*pc,'tanh')
        assert cfg['residual']==('box' if name=='box' else 'none' if name=='mlp' else 'strong')
        if name=='strong_w10':assert cfg['pde_weight']==.1
        with np.load(root/'prediction.npz') as z:
            np.testing.assert_array_equal(z['times_s'],T)
            p=z['frames'].astype(float)*4
        assert p.shape==ref.shape and np.isfinite(p).all() and p.max()<=LIM[1] and p.min()>=LIM[0]
        values[name]=p
        e=100*np.sqrt(((p-ref)**2).sum((1,2))/(ref**2).sum((1,2)))
        assert e.max()<70
        with (root/'diagnostics.csv').open(encoding='utf-8-sig') as f:
            old=list(csv.DictReader(f))
        np.testing.assert_allclose(e,[float(i['rel_l2'])*100 for i in old],rtol=5e-6,atol=1e-6)
        err[name]=e
    return values,err

def outline(z,w=MAP):
    # FVM 0.08 mm isocontour in physical cell-center coordinates.
    lines=contourpy.contour_generator(z=z).lines(.08)
    mask=Image.new('L',(w*3,w*3),0); d=ImageDraw.Draw(mask)
    for a in lines:
        xy=[(round((x+.5)*w*3/96),round((95.5-y)*w*3/96)) for x,y in a]
        d.line(xy,fill=235,width=5,joint='curve')
    return mask.resize((w,w),Image.Resampling.LANCZOS)
def plot_field(im,x,y,field,mask,w=MAP,lut=LUT,lim=LIM):
    # Do not smooth or clip a front by interpolating the input grid.
    tile=Image.fromarray(colored(field[::-1],lim,lut)).resize((w,w),Image.Resampling.NEAREST)
    tile.paste('white',(0,0,w,w),mask)
    im.paste(tile,(x,y))
def bar(im,x,y,width,lim=LIM,lut=LUT,height=18):
    a=np.linspace(lim[0],lim[1],width)[None,:]
    im.paste(Image.fromarray(colored(a,lim,lut)).resize((width,height)),(x,y))
def tag(d,x,y,txt,c):
    w=font(23,True).getlength(txt)+34
    d.rounded_rectangle((x,y-22,x+w,y+22),radius=22,fill=fade(c,.115))
    text(d,x+17,y-1,txt,23,c,True)
def linepath(draw,pts,c,width,scale=1):
    if len(pts)>1:
        draw.line([(round(x*scale),round(y*scale)) for x,y in pts],fill=c,width=round(width*scale),joint='curve')
def marker(d,x,y,c,r=7):
    d.ellipse((x-r-2,y-r-2,x+r+2,y+r+2),fill='white')
    d.ellipse((x-r,y-r,x+r,y+r),fill=c)
def labels(mode,g):
    if mode=='residuals' and g=='hybrid':return ('강형 PDE    λ = 1','Data + PDE + IC + BC')
    return LABELS[g]

# A common projection for the cross-section; the temporal trace is the full signed grid.
# Four maps are kept at equal magnification. All bounds are fixed in time and across clips.
def axes(d,x0,x1,y0,y1,xs,ys,xmax,ymin,ymax,shade=False):
    def xc(u):return x0+(x1-x0)*u/xmax
    def yc(v):return y1-(y1-y0)*(v-ymin)/(ymax-ymin)
    if shade:
        d.rectangle((x0,y0,xc(7),y1),fill='#f0f8f5')
        d.rectangle((xc(7),y0,x1,y1),fill='#fff3e8')
    for v in ys:
        d.line((x0,yc(v),x1,yc(v)),fill='#a7bac3' if v==0 else '#d7e2e5',width=2 if v==0 else 1)
        text(d,x0-12,yc(v),str(v),19,MUTED,False,'rm',True)
    for u in xs:
        x=xc(u)
        if u not in (0,xmax):d.line((x,y0,x,y1),fill='#dde5e9',width=1)
        text(d,x,y1+18,str(u),19,AMBER if shade and u==7 else MUTED,shade and u==7,'mm',True)
    if shade:
        for y in range(y0,y1,9): d.line((xc(7),y,xc(7),y+4),fill='#c47b49',width=2)
    return xc,yc

def backdrop(mode,err):
    im=Image.new('RGB',SIZE,BG); d=ImageDraw.Draw(im)
    d.rectangle((0,0,1920,128),fill='white')
    d.rectangle((54,34,61,100),fill=GREEN)
    text(d,80,46,HEAD[mode],37,INK,True)
    sub='10% 관측   ·   ' if mode=='residuals' else ''
    text(d,81,94,'HW2   /   '+sub+'30,000회 학습   ·   시드 17   ·   재생 속도 0.5배',22,MUTED)
    for x,g in zip(X,COLS[mode]):
        col=COL[g];title,sub=labels(mode,g)
        d.rounded_rectangle((x,152,x+8,207),4,fill=col)
        text(d,x+20,165,title,26 if len(title)>16 else 27,INK,True)
        text(d,x+20,201,sub,20,MUTED)
        if g!='fvm':
            text(d,x+MAP-88,200,'오차',18,MUTED,True,'rm')
        else:
            text(d,x+MAP,200,'96 × 96',21,MUTED,True,'rm',True)
    # Scale and coordinate key
    text(d,54,699,'두께 (mm)',22,INK,True)
    x=196; w=562
    bar(im,x,679,w)
    for v in [-2,-1,0,1,2,3,4]:
        center(d,x+(v+2)*w/6.1,715,str(v),18,MUTED)
    d.rectangle((810,687,830,707),fill='#aa3887')
    text(d,845,697,'음수 예측',21,MUTED)
    d.rounded_rectangle((1001,684,1048,710),4,fill=FV)
    d.line((1009,697,1040,697),fill='white',width=2)
    text(d,1061,697,'FVM 전선  ·  0.08 mm',21,MUTED)
    text(d,1865,697,'200 × 200 mm    /    흐름 방향   →',22,MUTED,False,'rm')
    for left in (54,978):
        d.rounded_rectangle((left,746,left+888,1031),18,fill='white',outline=BORDER,width=1)
    text(d,81,782,'중앙 단면의 두께 (mm)',25,INK,True)
    text(d,914,782,'x (mm)   ·   y = 100 mm',20,MUTED,False,'rm')
    text(d,1005,782,'시각별 상대 L₂ 오차 (%)',25,INK,True)
    text(d,1838,782,'시간 (s)   ·   전체 격자 / FVM 기준',20,MUTED,False,'rm')
    section=axes(d,124,898,820,986,[0,50,100,150,200],[-2,0,2,4],200,-2,4.1)
    trace=axes(d,1048,1822,820,986,[0,2,4,6,7,8,10],[0,20,40,60],10,0,70,True)
    tx,ty=trace
    for g in COLS[mode][1:]:
        linepath(d,[(tx(t),ty(v)) for t,v in zip(T,err[g])],fade(COL[g],.20),3)
    text(d,54,1054,'PDE PLAYGROUND     /     MECH0790',17,MUTED,True,digits=True)
    center(d,954,1054,'각 시각의 좌표에서 두께를 직접 예측    ·    7초 이후는 외삽',18,MUTED)
    text(d,1866,1054,'AI 활용   ·   OpenAI Codex',17,MUTED,False,'rm')
    return im,section,trace

def draw_frame(data,err,mode,base,k):
    canvas,section,trace=base
    im=canvas.copy()
    d=ImageDraw.Draw(im)
    t=T[k];phase=GREEN if k<=140 else AMBER
    tag(d,974,45,'학습 구간' if k<=140 else '시간 외삽',phase)
    text(d,1866,40,f't = {t:05.2f} s',37,INK,True,'rm',True)
    # Match the physical time boundary (7.00 s is still observed).
    x0,x1=980,1860
    pos=x0+(x1-x0)*t/10
    boundary=x0+(x1-x0)*.7
    d.line((x0,80,x1,80),fill='#d7e4e4',width=7)
    d.line((boundary,80,x1,80),fill='#f8dbc2',width=7)
    d.line((x0,80,min(pos,boundary),80),fill=GREEN,width=7)
    if k>140:d.line((boundary,80,pos,80),fill=AMBER,width=7)
    d.line((boundary,70,boundary,90),fill=AMBER,width=3)
    marker(d,pos,80,phase,9)
    for x,lab in [(x0,'0'),(boundary,'7초 · 관측 종료'),(x1,'10초')]:
        center(d,x,105,lab,18,AMBER if x==boundary else MUTED,True)
    ref=data['fvm'][k]
    mask=outline(ref)
    for x,g in zip(X,COLS[mode]):
        p=data[g][k]
        plot_field(im,x,TOP,p,mask)
        if g!='fvm':
            text(d,x+MAP,199,f'{err[g][k]:.1f}%',27,COL[g],True,'rm',True)
        # Small border ticks at half-width and at quarter-widths; no grid overlay on the solution.
        for q in [1,2,3]:
            length=10 if q==2 else 5
            for start,end in [((x,TOP+q*MAP/4),(x+length,TOP+q*MAP/4)),
                              ((x+q*MAP/4,TOP+MAP-1),(x+q*MAP/4,TOP+MAP-1-length))]:
                d.line([start,end],fill='#afcbd3',width=2)
    sx,sy=section;tx,ty=trace
    # Anti-alias the two evolving traces only, not the data for analysis.
    scale=3
    layers=Image.new("RGBA",(1770*scale,185*scale))
    graph=ImageDraw.Draw(layers)
    def curve(x,y,c,width):
        linepath(graph,[(a-110,b-810) for a,b in zip(x,y)],c,width,scale)
    curve([tx(t),tx(t)],[820,986],'#728d9b',1.45)
    for g in COLS[mode][1:]:
        curve(tx(T[:k+1]),ty(err[g][:k+1]),COL[g],3.7)
        z=data[g][k]
        curve(sx((np.arange(96)+.5)*200/96),sy(z[47:49].mean(0)),COL[g],3.5)
    curve(sx((np.arange(96)+.5)*200/96),sy(ref[47:49].mean(0)),FV,2.75)
    overlay=layers.resize((1770,185),Image.Resampling.LANCZOS)
    im.paste(overlay,(110,810),overlay)
    for g in COLS[mode][1:]:
        marker(d,tx(t),ty(err[g][k]),COL[g],6)
    return im

def encoder(file,frames=201):
    ff=shutil.which('ffmpeg')
    if not ff: raise RuntimeError('ffmpeg with libx264 required')
    return subprocess.Popen([ff,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080',
         '-r','10','-i','-','-frames:v',str(frames),'-an','-vf','scale=out_color_matrix=bt709,format=yuv420p',
         '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
         '-c:v','libx264','-threads','5','-crf','15','-g','10','-preset','veryfast',
         '-movflags','+faststart','-metadata','comment=HW2 FVM and neural time slices. OpenAI Codex assisted with visualization.',
         str(file)],stdin=subprocess.PIPE)
def render(mode,preview=False):
    fields,err=load_fields()
    base=backdrop(mode,err)
    MEDIA.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    if preview:
        for k in (0,140,200):
            draw_frame(fields,err,mode,base,k).save(OUT/f'{mode}-{k}.png')
        return
    stem='hw2-'+mode
    tmp=OUT/(stem+'.mp4')
    proc=encoder(tmp)
    try:
        for k in range(len(T)):
            frame=draw_frame(fields,err,mode,base,k)
            if k in (0,140,170,200):
                frame.save(OUT/f'{mode}-{k}.png')
                if k==170:frame.save(MEDIA/(stem+'.jpg'),quality=94,subsampling=0)
            proc.stdin.write(frame.tobytes())
            if k%50==0:print(mode,k,flush=True)
    finally:
        proc.stdin.close()
        result=proc.wait()
    if result: raise RuntimeError(f'ffmpeg exit {result}')
    tmp.replace(MEDIA/(stem+'.mp4'))
    print(stem, "201 frames at 10 fps, 20.1 s",flush=True)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=COLS,nargs='+',default=list(COLS))
    parser.add_argument('--preview',action='store_true')
    opts=parser.parse_args()
    for mode in opts.mode:render(mode,opts.preview)
