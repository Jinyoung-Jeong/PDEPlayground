"""Check the local comparison videos and build a 7 s / 10 s reference sheet.
AI use: OpenAI Codex assisted with visualization and validation.
"""
from time_movies import (np,Image,ImageDraw,OUT,MEDIA,COLS,COL,MUTED,INK,GREEN,AMBER,T,
                         TOP,MAP,X,load_fields,plot_field,outline,colored,labels,backdrop,draw_frame,
                         text,center,bar,shutil,subprocess,csv)
import json
def comparison(data,err,mode):
    groups=COLS[mode]
    W,H=1600,1000
    canvas=Image.new('RGB',(W,H),'#f1f5f5')
    d=ImageDraw.Draw(canvas)
    d.rectangle((0,0,W,97),fill='white')
    title='학습 조건' if mode=='models' else 'PDE 가중치와 잔차 형식'
    text(d,32,46,f'7초와 10초의 액막 두께 비교    /    {title}',33,INK,True)
    text(d,W-34,47,'30,000회 학습   ·   시드 17',23,MUTED,True,'rm')
    starts=[172+i*352 for i in range(4)]
    w=336
    for j,(x,g) in enumerate(zip(starts,groups)):
        a,b=labels(mode,g)
        center(d,x+w/2,135,a,24,COL[g],True)
        center(d,x+w/2,170,b,19,MUTED)
        d.line((x,193,x+w-1,193),fill=COL[g],width=5)
    for k,y in [(140,196),(200,551)]:
        c=GREEN if k==140 else AMBER
        text(d,25,y+131,str(int(T[k]))+'초',43,c,True)
        text(d,25,y+186,'학습 종료' if k==140 else '시간 외삽',23,INK,True)
        mask=outline(data['fvm'][k],w)
        for x,g in zip(starts,groups):
            z=data[g][k]
            plot_field(canvas,x,y,z,mask,w)
            if g=='fvm':
                val='FVM 기준'
            else:val=f'오차 {err[g][k]:.1f}%'
            d.rounded_rectangle((x+10,y+9,x+152,y+49),8,fill='#0c243b')
            text(d,x+22,y+28,val,21,'#ffffff',True)
    text(d,30,939,'두께 (mm)',21,INK,True)
    x=169;w=396
    bar(canvas,x,920,w)
    for v in [-2,-1,0,1,2,3,4]:center(d,x+(v+2)*w/6.1,958,str(v),18,MUTED)
    text(d,603,926,'흰 선은 FVM 전선(0.08 mm), 보라색은 음수 두께입니다.',22,INK,True)
    text(d,603,960,'오차는 각 시각의 전체 격자에서 계산한 FVM 기준 상대 L₂입니다.',20,MUTED)
    text(d,W-36,960,'AI 활용   ·   OpenAI Codex',16,MUTED,False,'rm')
    canvas.save(OUT/f'{mode}-7s-10s.png')
def validate(data,err,mode):
    src=MEDIA/f'hw2-{mode}.mp4'
    assert (MEDIA/f'hw2-{mode}.jpg').is_file()
    cmd=[shutil.which('ffmpeg'),'-v','error','-i',str(src),'-an','-vf','scale=960:540:flags=area',
         '-f','rawvideo','-pix_fmt','rgb24','-']
    n=960*540*3
    keys=[]
    errors=[]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        for k in range(201):
            buf=proc.stdout.read(n)
            assert len(buf)==n
            dec=np.frombuffer(buf,dtype='uint8').reshape(540,960,3)
            if k in (0,20,80,139,140,141,170,200):
                full=draw_frame(data,err,mode,backdrop(mode,err),k)
                preview=full.resize((960,540),Image.Resampling.BOX)
                diff=np.abs(dec.astype(float)-np.asarray(preview))
                keys.append(dict(k=k,time_s=T[k],mean_rgb_difference=round(diff.mean(),4)))
                assert diff.mean()<4.5,(k,diff.mean())
            # All 201 decoded map frames must match their own FVM and prediction fields.
            for j,g in enumerate(COLS[mode]):
                x=X[j]//2; y=TOP//2;w=MAP//2
                patch=dec[y:y+w,x:x+w]
                expected=np.asarray(Image.fromarray(colored(data[g][k,::-1])).resize((w,w),Image.Resampling.NEAREST))
                mae=float(abs(expected.astype(float)-patch).mean())
                errors.append(mae)
        assert not proc.stdout.read(1)
        assert proc.wait()==0
    assert max(errors)<6.0,max(errors)
    return dict(file=src.name,frame_count=201,decoded_maps=len(errors),max_mean_rgb_difference=max(errors),keyframes=keys)
def main():
    data,err=load_fields()
    assert set(err)==set(COL)-{'fvm'}
    result=[]
    for mode in COLS:
        comparison(data,err,mode)
        info=validate(data,err,mode)
        result.append(info)
        print('PASS',mode,info['decoded_maps'],'decoded fields. Max mean RGB difference',round(info['max_mean_rgb_difference'],3))
    with (OUT/'times.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['frame','physical_time_s','video_time_s','extrapolation']+[g+'_grid_l2_pct' for g in err])
        for k,t in enumerate(T):w.writerow([k,t,k/10,int(k>140)]+[v[k] for v in err.values()])
    (OUT/'checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
if __name__=='__main__':main()
