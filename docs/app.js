'use strict';
// AI assistance: OpenAI Codex. All computations and file imports stay on this device.
const $ = id => document.getElementById(id);
let lang='ko', view='map', preset='base', custom=null, experiment=null, prediction=null;
let playing=false, speed=1, last=0, yaw=-.64, pitch=.55, job=0, worker=null, debounce;
const L=(ko,en)=>lang==='ko'?ko:en, tr=key=>L(...words[key]);
const pct=x=>(100*x).toFixed(2)+'%', fmt=x=>x.toExponential(2), num=id=>+$(id).value;
menu.shape.splice(2,0,['tail','봉우리만 · 바탕막 없음','Mound without base']);
menu.presets.splice(3,0,['pair','바탕막 효과','Base film effect']);
function nameOf(key,id){const row=menu[key].find(x=>x[0]===id);return row?L(row[1],row[2]):id}
function buttons(id,chosen){
 $(id).innerHTML=menu[id].map(([k,a,b])=>'<button data-key="'+k+'" aria-pressed="'+(chosen===k)+'">'+L(a,b)+'</button>').join('');
}
function selectText(id,key){
 const s=$(id),v=s.value;
 s.innerHTML=menu[key].filter(r=>id!=='shape2'||r[0]!=='custom'||custom).map(([k,a,b])=>'<option value="'+k+'">'+L(a,b)+'</option>').join('');
 if([...s.options].some(o=>o.value===v))s.value=v;
}
function language(){
 document.documentElement.lang=lang;$('lang').textContent=L('English','한국어');
 document.querySelectorAll('[data-i]').forEach(el=>el.textContent=tr(el.dataset.i));
 for(const id of ['shape','shape2','compare'])selectText(id,id==='shape2'?'shape':id);
 buttons('presets',preset);buttons('views',view);playText();readControls();
 const rows=Benchmark.rows.map(r=>'<tr>'+[r.n+'²',pct(r.flatError),pct(r.inclinedError),fmt(r.drift),r.steps].map(x=>'<td>'+x+'</td>').join('')+'</tr>');
 $('gridTest').innerHTML='<thead><tr>'+L(['격자','수평면 L₂','24° 차이 L₂','24° 체적 오차','스텝 수'],['Grid','Flat L₂','24° gap L₂','24° volume drift','Steps']).map(v=>'<th>'+v+'</th>').join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody>';
 // Fixed 24-degree grid study from tests/prewet.py. All values in percent.
 const cases=[[L('마른 바닥 · 원형','Dry cap'),4.084,2.522,1.367],[L('봉우리만','Mound only'),3.515,2.268,1.369],[L('봉우리 + 0.4 mm','Mound + 0.4 mm'),3.319,2.052,1.207]];
 $('wetTest').innerHTML='<tr><th>'+L('초기조건','Release')+'</th><th>64²</th><th>96²</th><th>128²</th></tr>'+cases.map(([s,...v])=>'<tr><td>'+s+'</td>'+v.map(a=>'<td>'+a.toFixed(2)+'%</td>').join('')+'</tr>').join('');
 $('wetTitle').textContent=L('얇은 바탕막의 효과','What changes with a base film?');
 $('wetText').textContent=L('24°에서 각 경우의 256² 기준해와 비교한 상대 L₂ 차이다. 바탕막은 빼고 초과 두께만 비교했다. 아래 두 행은 같은 봉우리다. 0.4 mm를 깔면 격자 간 차이가 작아져도 전선은 가파를 수 있다.','Relative L₂ differences at 24° use each case’s 256² reference, with the base subtracted. The last two rows share the same mound. Adding a 0.4 mm film reduces the grid gap here, but steep gradients can persist.');
 $('compareWet').textContent=L('같은 봉우리로 비교하기 ↑','Compare matched mounds ↑');
 document.querySelector('.math').innerHTML='∂h/∂t + K sin θ ∂(h³)/∂x = K cos θ ∇·(h³∇h)<small>'+L('무차원식','Scaled equation')+' &nbsp; ∂ₛu + A ∂ₓ(u³) = (B/4) Δ(u⁴) &nbsp; · &nbsp; u = h/H</small>';
 $('theory').innerHTML=topics.map(([a,b,c,d])=>'<article><h3>'+L(a,b)+'</h3><p>'+L(c,d)+'</p></article>').join('')+
 '<article><h3>'+L('근거 문헌','Sources')+'</h3><p><a target="_blank" rel="noopener" href="https://doi.org/10.1017/S0022112092002520">Lister, J. R. (1992).</a> Viscous flows down an inclined plane from point and line sources. <i>J. Fluid Mech.</i> 242, 631–653.</p><p><a target="_blank" rel="noopener" href="https://doi.org/10.1017/S0022112082001797">Huppert, H. E. (1982).</a> The propagation of two-dimensional and axisymmetric viscous gravity currents over a rigid horizontal surface. <i>J. Fluid Mech.</i> 121, 43–58.</p></article>'+
 '<article><h3>'+L('데이터 형식','Reusing your data')+'</h3><p>'+L('데이터를 누르면 수치해 41개 시각의 두께장을 JSON으로 저장한다. 동일한 설정과 시간·공간 격자를 사용한 모델의 예측값으로 frames를 교체하면 예측 데이터 비교에 사용할 수 있다. 오차는 A에서 B를 뺀 값이다.','Download 41 solution fields as JSON. Replace frames with predictions on identical grids, time samples and settings, then select Load prediction file to compare. Differences use A minus B.')+'</p></article>';
 if(experiment){showRun();draw()}
}
function readControls(){
 const a=num('angle'),nu=num('nu'),r=num('radius'),n=num('grid'),shape=$('shape').value,c=$('compare').value;
 const isExact=c==='exact',pa=c==='parameters';
 $('angleV').textContent=a+'°';$('nuV').textContent=nu.toLocaleString('en-US')+' mm²/s';
 $('radiusV').textContent=(20*r).toFixed(2)+' cm';$('angle2V').textContent=num('angle2')+'°';
 $('nu2V').textContent=num('nu2').toLocaleString('en-US')+' mm²/s';
 $('radius').parentElement.hidden=shape==='custom';
 $('angle').disabled=isExact;$('shape').disabled=isExact;$('edit').disabled=isExact;
 $('grid2').hidden=c!=='grid';$('shape2').hidden=c!=='shapes';
 $('altTilt').hidden=$('altVisc').hidden=!pa;$('ai').hidden=c!=='ai';
 $('aiNote').textContent=prediction?L('파일을 읽었어.','File read.'):L('동일 조건의 JSON을 선택하면 예측을 표시한다.','Choose a matching JSON file to plot predictions.');
 const notes={
 level:L('B는 같은 점성과 초기조건을 유지하고 경사만 0°로 설정한다.','B keeps viscosity and initial data fixed and sets the tilt to zero.'),
 parameters:L('두 계산에 같은 초기 두께장을 사용한다.','Both runs use the same initial film.'),
  shapes:preset==='wet'?L('원형 액막과 바탕막 위의 봉우리는 모양·체적도 다르다. 바탕막만 바꾸려면 바탕막 효과를 선택한다.','Shape and volume both change here. Choose Base film effect to keep mound shape fixed.'):L('경사와 점성은 동일하다. 바탕막 효과 프리셋은 같은 봉우리에 0.4 mm를 더한다.','Same tilt and viscosity. Base film effect adds 0.4 mm to an identical mound.'),
 grid:L('다른 격자와의 차이는 B의 셀 평균을 A에 면적 가중 투영하여 계산한다.','Cell averages of B are projected onto grid A by overlap area.'),
 exact:L('해석해에 맞춰 A도 수평면의 원형 액막으로 고정한다.','A is locked to the flat circular release for this test.'),
 ai:L('파일은 기기에서만 읽는다. 형식은 데이터 내보내기와 같다.','Local files only. Use the same format as the exported data.')
 };
 $('compareNote').textContent=notes[c];
 return {n,angle:a,nu,radius:r,shape,custom:shape==='custom'?custom:null};
}
function resetPreset(id){
 preset=id;prediction=null;$('prediction').value='';
 const wet=id==='wet',flat=id==='flat',double=id==='double',sharp=id==='sharp',pair=id==='pair';
 $('grid').value='96';$('grid2').value='128';$('angle').value=flat?0:sharp?40:24;
 $('nu').value=sharp?1000:2000;$('radius').value=.135;
 $('shape').value=double?'twin':pair?'tail':'cap';$('shape2').value='prewet';
 $('compare').value=flat?'exact':(wet||pair)?'shapes':'level';
 $('angle2').value=10;$('nu2').value=2000;$('time').value=30;
 $('slice').value=.5;$('front').checked=true;$('contours').checked=$('vectors').checked=false;
 yaw=-.64;pitch=.55;view='map';buttons('views',view);buttons('presets',id);
 schedule();
}
function projected(src,m,n){
 if(m===n)return src;
 const out=new Float64Array(n*n);
 for(let j=0;j<n;j++)for(let i=0;i<n;i++){
  const a=i*m/n,b=(i+1)*m/n,c=j*m/n,d=(j+1)*m/n;
  for(let y=Math.floor(c);y<Math.ceil(d);y++)for(let x=Math.floor(a);x<Math.ceil(b);x++){
   const w=(Math.min(x+1,b)-Math.max(x,a))*(Math.min(y+1,d)-Math.max(y,c));
   out[j*n+i]+=w*src[y*m+x]*(n/m)**2;
  }
 }
 return out;
}
function gap(x,y){
 let e=0,d=0;for(let i=0;i<x.length;i++){e+=(x[i]-y[i])**2;d+=y[i]**2}
 return d>0?Math.sqrt(e/d):e?Infinity:0;
}
function configEqual(a,b){
 return ['n','angle','nu','radius','shape'].every(k=>a[k]===b[k])&&
  (a.shape!=='custom'||(a.custom?.length===b.custom?.length&&a.custom.every((x,i)=>x===b.custom[i])));
}
function execute(cfgs){
 if(location.protocol==='file:'||typeof Worker==='undefined')return Promise.resolve(cfgs.map(c=>Film.solve(c)));
 return new Promise((resolve,reject)=>{
  worker=new Worker('worker.js');worker.onmessage=e=>e.data.error?reject(new Error(e.data.error)):resolve(e.data.runs);
  worker.onerror=e=>reject(new Error(e.message||'Worker error'));worker.postMessage(cfgs);
 });
}
function schedule(delay=0,restart=false){
 pause();clearTimeout(debounce);job++;if(worker){worker.terminate();worker=null}
 const ticket=job, cfg=readControls();
 $('status').textContent=L('계산 중…','Solving…');$('status').parentElement.classList.add('pending');
 $('save').disabled=$('play').disabled=true;
 debounce=setTimeout(async()=>{
  const started=performance.now(),c=$('compare').value;
  try{
   const b={...cfg};if(c==='level')b.angle=0;
   if(c==='parameters'){b.angle=num('angle2');b.nu=num('nu2')}
   if(c==='grid')b.n=num('grid2');
   if(c==='shapes'){b.shape=$('shape2').value;b.custom=b.shape==='custom'?custom:null}
   if(c==='ai'&&!prediction)b.angle=0;
   if(c==='ai'&&prediction&&!configEqual(cfg,prediction.cfg))throw Error(L('예측 파일의 실험 조건이 다르다. 다시 선택해 줘.','Prediction settings do not match. Choose another file.'));
   const catalog=[],add=o=>{const found=catalog.findIndex(a=>configEqual(a,o));return found>=0?found:catalog.push(o)-1};
   const first=add(cfg),second=c==='exact'||(c==='ai'&&prediction)?null:add(b);
   const flat=add({...cfg,shape:'cap',custom:null,angle:0});
   const runs=await execute(catalog);
   if(ticket!==job)return;
   const left=runs[first],bench=runs[flat],right=second!==null?runs[second]:{n:cfg.n,...Film.coefficients(cfg),
     frames:c==='exact'?Array.from({length:41},(_,i)=>Film.exact(cfg,i/40)):prediction.frames};
   const error=gap(bench.frames[40],Film.exact(cfg,1));
   experiment={cfg,b,left,right,c,error,elapsed:performance.now()-started,pred:!!prediction&&c==='ai'};
   $('play').disabled=$('save').disabled=false;showRun();draw();if(restart)$('play').click();
  }catch(e){if(ticket===job){$('status').textContent=e.message;$('compareNote').textContent=e.message}}
  finally{if(ticket===job&&worker){worker.terminate();worker=null}}
 },delay);
}
function showRun(){
 const {left,right,cfg,b,c,error,elapsed,pred}=experiment;
 $('status').parentElement.classList.remove('pending');
 $('status').textContent=cfg.n+'²   ·   '+left.steps+L(' 스텝',' steps')+'   ·   '+Math.round(elapsed)+' ms';
 const volume=160*left.frames[0].reduce((s,v)=>s+v,0)/cfg.n**2;
 const measures=[[L('초기 체적','Initial volume'),volume.toFixed(3),'mL'],
 [L('최대 체적 상대오차','Max volume drift'),fmt(left.drift),''],
 [L('최소 두께','Minimum thickness'),(left.min*4).toFixed(3),'mm'],
 [L('수평면 상대 L₂','Flat relative L₂'),pct(error),'']];
 $('diagnostics').innerHTML=measures.map(([a,v,u])=>'<div><span>'+a+'</span><b>'+v+' <small>'+u+'</small></b></div>').join('');
 $('diagnosticHelp').textContent=L('앞 세 값은 A의 결과다. L₂는 같은 격자·점성·반경에서 별도로 계산한 수평 원형 액막과 정확해의 10초 시점 비교다.','The first three values refer to A. L₂ is an independent flat-cap test at 10 s with matching grid, viscosity and radius.');
 if(c==='ai'&&!pred)$('aiNote').textContent=L('아직 예측값이 없어 수평면 FVM을 표시한다.','Showing flat FVM until a prediction is loaded.');
}
function labelRun(o){return nameOf('shape',o.shape)+' · '+o.angle+'° · '+o.n+'²'+(experiment?.c==='parameters'?' · '+o.nu+' mm²/s':'')}
function paint(canvas,run,more={}){
 const k=num('time');
 Plots.draw(canvas,{...run,type:view,values:run.frames[k],index:k,mode:'field',vmax:1,slice:num('slice'),lang,yaw,pitch,
 front:$('front').checked,contours:$('contours').checked,vectors:$('vectors').checked,...more});
}
function draw(){
 if(!experiment)return;
 const {left,right,cfg,b,c,pred}=experiment, f=num('time'),T=(f/4).toFixed(2);
 const profile=view==='profile',delta=view==='difference',wide=profile||delta;
 const captionA=labelRun(cfg),captionB=c==='exact'?L('수평면 해석해','Flat exact solution'):pred?L('불러온 예측','Imported prediction'):labelRun(b);
 $('clock').textContent=T+' s';$('sliceV').textContent=(num('slice')*20).toFixed(1)+' cm';
 $('charts').className=wide?'wide':view==='surface'?'orbit':'';
 $('options').hidden=view!=='map';$('slicer').hidden=!(profile||view==='time');$('surfaceNote').hidden=view!=='surface';
 $('caption1').innerHTML=wide?(profile?'<b>A</b>'+captionA+' &nbsp; / &nbsp; <span style="color:#ffbf77">B ╌╌ </span>'+captionB:'<b>A − B</b>'+L('두께 차이','Thickness difference')+' · '+T+' s'):'<b>A</b>'+captionA;
 $('caption2').innerHTML='<b>B</b>'+captionB;
 const x=left.frames[f], y=projected(right.frames[f],right.n,left.n);
 if(delta){
   let max=1e-9;const dif=x.map((v,i)=>{const d=v-y[i];max=Math.max(max,Math.abs(d));return d});
   paint($('plot1'),left,{type:'map',mode:'difference',values:dif,vmax:max<1e-8?.01:max});
 }else if(profile)paint($('plot1'),left,{refValues:y});
 else {paint($('plot1'),left);paint($('plot2'),right)}
 const rel=gap(x,y);
 const readout=L('왼쪽 계수 ','Run 1 coefficients ')+'A = '+left.A.toFixed(4)+'   B = '+left.B.toFixed(5)+'   ·   '+(c==='exact'?L('상대 오차','Relative error'):L('전체 두께장 상대 차이','Relative total field gap'))+' '+(Number.isFinite(rel)?pct(rel):'—');
 $('readout').textContent=readout;$('readout').dataset.restore=readout;
}
function playText(){$('play').textContent=playing?L('Ⅱ 정지','Ⅱ Pause'):L('▶ 재생','▶ Play')}
function pause(){playing=false;playText()}
function tick(t){
 if(!playing)return;
 if(t-last>=115/speed){last=t;const f=num('time');if(f>=40){pause();return}$('time').value=f+1;draw()}
 requestAnimationFrame(tick);
}
$('play').onclick=()=>{if(playing)return pause();if(num('time')===40)$('time').value=0;playing=true;playText();requestAnimationFrame(tick)};
$('speed').onclick=()=>{speed=speed===1?2:speed===2?.5:1;$('speed').textContent=speed+'×'};
$('time').oninput=()=>{pause();draw()};
for(const key of ['slice','front','contours','vectors'])$(key).oninput=draw;
$('views').onclick=e=>{const btn=e.target.closest('button');if(btn){view=btn.dataset.key;buttons('views',view);draw()}};
$('lang').onclick=()=>{lang=lang==='ko'?'en':'ko';language()};
$('reset').onclick=()=>resetPreset('base');
$('replay').onclick=()=>{resetPreset('base');$('lab').scrollIntoView()};
$('compareWet').onclick=()=>{resetPreset('pair');$('lab').scrollIntoView()};
$('presets').onclick=e=>{const btn=e.target.closest('button');if(btn)resetPreset(btn.dataset.key)};
function unselect(){preset='';buttons('presets',preset)}
for(const key of ['angle','angle2','nu','nu2','radius','grid','grid2','shape','shape2','compare']){
 $(key).oninput=()=>{
  if(key==='shape'&&$('shape').value==='custom'&&!custom){$('shape').value=experiment?.cfg.shape||'cap';openEditor();return}
  if($('compare').value==='exact'){$('shape').value='cap';$('angle').value=0}
  if(key==='compare'||$('compare').value==='ai'){prediction=null;$('prediction').value=''}
  unselect();schedule(85);
 };
}
for(const id of ['plot1','plot2']){
 const el=$(id);let turn=null;
 el.onpointerdown=e=>{if(view==='surface'){turn=[e.clientX,e.clientY,yaw,pitch];el.setPointerCapture(e.pointerId)}};
 el.onlostpointercapture=el.onpointerup=el.onpointercancel=()=>turn=null;
 el.onpointermove=e=>{
  if(!experiment)return;
  if(view==='surface'&&turn){yaw=turn[2]+(e.clientX-turn[0])*.012;pitch=Math.max(.12,Math.min(1.45,turn[3]+(e.clientY-turn[1])*.01));draw();return}
  const box=el.getBoundingClientRect(),uv=Plots.valueAt(el,e.clientX-box.left,e.clientY-box.top);
  if(!uv||view!=='map')return;
  const run=id==='plot1'?experiment.left:experiment.right,n=run.n;
  const value=run.frames[num('time')][Math.min(n-1,Math.floor(uv.y*n))*n+Math.min(n-1,Math.floor(uv.x*n))];
  $('readout').textContent=(id==='plot1'?'A':'B')+'   x = '+(uv.x*20).toFixed(2)+' cm   y = '+(uv.y*20).toFixed(2)+' cm    h = '+(4*value).toFixed(4)+' mm';
 };
 el.onpointerleave=()=>$('readout').textContent=$('readout').dataset.restore||'';
}
$('save').onclick=()=>{
 const {left,cfg}=experiment;
 const record={format:'pde-playground/film-v1',solver:'FVM',cfg:{...cfg,custom:cfg.custom?Array.from(cfg.custom):null},
   units:{length_m:.2,height_m:.004,time_s:10},times_s:left.frames.map((_,i)=>i/4),frames:left.frames.map(x=>Array.from(x))};
 const blob=new Blob([JSON.stringify(record)],{type:'application/json'}),a=document.createElement('a');
 a.href=URL.createObjectURL(blob);a.download='film-'+cfg.shape+'-'+cfg.n+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
};
$('prediction').onchange=async()=>{
 const file=$('prediction').files[0];if(!file)return;
 try{
  if(file.size>32000000)throw Error();
  const a=JSON.parse(await file.text()),cfg=readControls();
  if(a.format!=='pde-playground/film-v1'||!configEqual(cfg,a.cfg)||a.units.length_m!==.2||a.units.height_m!==.004||a.units.time_s!==10||
     a.times_s.length!==41||!a.times_s.every((t,i)=>t===i/4)||!Array.isArray(a.frames)||a.frames.length!==41||
     !a.frames.every(x=>Array.isArray(x)&&x.length===cfg.n**2&&x.every(v=>Number.isFinite(v)&&Math.abs(v)<100)))throw Error();
  prediction={cfg:a.cfg,frames:a.frames.map(x=>Float64Array.from(x))};schedule();
 }catch{ $('aiNote').textContent=L('파일 형식 또는 실험 조건이 다르다. 기존 화면을 유지한다.','Data or settings mismatch. Previous view retained.');$('prediction').value=''}
};
window.addEventListener('resize',draw);
language();resetPreset('base');
