'use strict';
// AI assistance: OpenAI Codex. All computations and file imports stay on this device.
const $ = id => document.getElementById(id);
let basis='total',lang='ko', view='map', preset='base', custom=null, experiment=null, prediction=null;
let playing=false, speed=1, last=0, yaw=-.64, pitch=.55, job=0, worker=null, debounce;
const L=(ko,en)=>lang==='ko'?ko:en, tr=key=>L(...words[key]);
const pct=x=>(100*x).toFixed(2)+'%', fmt=x=>x.toExponential(2), num=id=>+$(id).value;
menu.shape.splice(2,0,['tail','봉우리만 · 바탕막 없음','Mound without base']);
menu.presets.splice(2,0,['pair','바탕막 효과','Base film effect']);
function nameOf(key,id){const row=menu[key].find(x=>x[0]===id);return row?L(row[1],row[2]):id}
function buttons(id,chosen){
 const toggle={presets:'morePresets',views:'moreViews'}[id];
 const expanded=toggle&&$(toggle).getAttribute('aria-expanded')==='true';
 $(id).innerHTML=menu[id].map(([k,a,b],i)=>'<button '+(toggle&&i>=3&&!expanded&&k!==chosen?'hidden ':'')+'data-key="'+k+'" aria-pressed="'+(chosen===k)+'">'+L(a,b)+'</button>').join('');
}
for(const [toggle,group] of [['morePresets','presets'],['moreViews','views']]){
 $(toggle).onclick=()=>{
  $(toggle).setAttribute('aria-expanded',$(toggle).getAttribute('aria-expanded')!=='true');
  buttons(group,group==='presets'?preset:view);
 };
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
 const ref96=Benchmark.rows.find(row=>row.n===96);
 const checks=[
  [L('수평면 · 해석해 대비','Flat · vs exact'),pct(ref96.flatError),L('원형 액막 두께 오차','Cap thickness error')],
  [L('24° · 256² 대비','24° · vs 256²'),pct(ref96.inclinedError),L('원형 액막 격자 차이','Cap grid gap')],
  [L('24° · 바탕막 0 → 0.4 mm','24° · base film 0 → 0.4 mm'),pct(ref96.tailError)+' → '+pct(ref96.prewetError),L('같은 봉우리의 격자 차이','Grid gaps for matched mounds')]
 ];
 $('fixedResults').innerHTML=checks.map(([heading,v,sub])=>'<div><span>'+heading+'</span><b>'+v+'</b><span>'+sub+'</span></div>').join('')+
  '<p>'+L('96² 격자에서 두께장으로 구한 상대 L₂ 값이다. 경사면은 각 조건의 256² 수치해와 비교했다.','Relative L₂ values on a 96² grid. Each inclined case uses its own 256² numerical reference.')+'</p>';
 const rows=Benchmark.rows.map(r=>'<tr>'+[r.n+'²',pct(r.flatError),pct(r.inclinedError),fmt(r.drift),r.steps].map(x=>'<td>'+x+'</td>').join('')+'</tr>');
 $('gridTest').innerHTML='<thead><tr>'+L(['격자','수평면 L₂','24° 차이 L₂','24° 체적 오차','스텝 수'],['Grid','Flat L₂','24° gap L₂','24° volume drift','Steps']).map(v=>'<th>'+v+'</th>').join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody>';
 // Full precision fractions are generated in Python. Round once for display.
 const cases=[[L('마른 바닥 · 원형','Dry cap'),'inclinedError'],[L('봉우리만','Mound only'),'tailError'],[L('봉우리 + 0.4 mm','Mound + 0.4 mm'),'prewetError']];
 $('wetTest').innerHTML='<tr><th>'+L('초기조건','Release')+'</th>'+Benchmark.rows.map(r=>'<th>'+r.n+'²</th>').join('')+'</tr>'+cases.map(([s,key])=>'<tr><td>'+s+'</td>'+Benchmark.rows.map(r=>'<td>'+pct(r[key])+'</td>').join('')+'</tr>').join('');
 const columns=L(['격자','24° 전선 X (cm)','수평 반경 (cm)','반경 상대차'],['Grid','24° tip X (cm)','Flat radius (cm)','Radius gap']);
 $('frontTest').innerHTML='<thead><tr>'+columns.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+Benchmark.rows.map(r=>'<tr>'+[r.n+'²',r.xCm.toFixed(4),r.radiusCm.toFixed(4),pct(r.radiusError)].map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody>';
 const ref=Benchmark.refXCm.toFixed(4),rad=Benchmark.exactRadiusCm.toFixed(4);
 $('trackText').textContent=L('0.08 mm 등고선을 기준으로 수평면의 해석 반경은 '+rad+' cm이다. 24°에서는 256² 수치해의 전선 위치가 '+ref+' cm다. 전선 위치는 한 셀씩 바뀌므로 격자별 차이가 고르게 줄지는 않는다.','For the 0.08 mm contour, the analytic flat radius is '+rad+' cm. At 24°, the 256² numerical tip is at '+ref+' cm. Cell-sized jumps in position can make the grid differences nonmonotonic.');
 $('wetTitle').textContent=L('얇은 바탕막의 효과','What changes with a base film?');
 $('wetText').textContent=L('24°에서 각 경우의 256² 기준해와 비교한 상대 L₂ 차이다. 바탕막은 빼고 초과 두께만 비교했다. 아래 두 행은 같은 봉우리다. 바탕막이 없는 봉우리도 가우스 꼬리는 양수다. 0.4 mm를 깔면 격자 간 차이가 작아져도 전선은 가파를 수 있다.','Relative L₂ differences at 24° use each case’s 256² reference, with the base subtracted. The last two rows use the same mound, whose Gaussian tails remain positive even without a base. Adding a 0.4 mm film reduces the grid gap here, but steep gradients can persist.');
 $('compareWet').textContent=L('같은 봉우리로 비교하기 ↑','Compare matched mounds ↑');
 document.querySelector('.math').innerHTML='∂d/∂s + K sin θ ∂(d³)/∂X = (K cos θ/4) ∇²<sub>X,Y</sub>(d⁴)<small>'+L('무차원식','Scaled equation')+' &nbsp; ∂h/∂t + A ∂(h³)/∂x = (B/4) ∇²(h⁴) &nbsp; · &nbsp; h = d/H</small>';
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
 document.querySelector('label[for="radius"]').textContent=['tail','prewet','gaussian'].includes(shape)?
  L('폭 척도 R','Width scale R'):tr('radius');
 $('angle').disabled=isExact;$('shape').disabled=isExact;$('edit').disabled=isExact;
 if(c==='grid'){
  for(const opt of $('grid2').options)opt.disabled=+opt.value===n;
  if(num('grid2')===n)$('grid2').value=n===128?'96':'128';
 }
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
 preset=id;basis=id==='pair'?'excess':'total';prediction=null;$('prediction').value='';
 const wet=id==='wet',flat=id==='flat',double=id==='double',sharp=id==='sharp',pair=id==='pair';
 $('grid').value='96';$('grid2').value='128';$('angle').value=flat?0:sharp?40:24;
 $('nu').value=sharp?1000:2000;$('radius').value=.135;
 $('shape').value=double?'twin':pair?'tail':'cap';$('shape2').value='prewet';
 $('compare').value=flat?'exact':(wet||pair)?'shapes':'level';
 $('angle2').value=10;$('nu2').value=2000;$('time').value=40;
 $('charts').removeAttribute('data-second');
 $('slice').value=.5;$('front').checked=true;$('contours').checked=$('vectors').checked=false;
 yaw=-.64;pitch=.55;view='map';buttons('views',view);buttons('presets',id);
 schedule();
}
function projected(src,m,n){
 return m===n?src:Film.resample(src,n);
}
function gap(x,y,reference=y){
 let e=0,d=0;for(let i=0;i<x.length;i++){e+=(x[i]-y[i])**2;d+=reference[i]**2}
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
// Preserve physical fields for arrows and export. Only the diagnostics and
// plotted fields can use the excess above the uniform base of 0.4 mm.
function volumeStats(run) {
 const mass=a=>a.reduce((s,v)=>s+v,0)/(run.n**2),initial=mass(run.frames[0]);
 return {volume:160*initial,drift:Math.max(...run.frames.map(a=>initial?Math.abs(mass(a)/initial-1):0))};
}
function excessRun(run,shape) {
 if(shape!=='prewet')return run;
 const frames=run.frames.map(a=>a.map(v=>v-.1));
 const out={...run,frames,min:run.min-.1};
 return {...out,...volumeStats(out)};
}
function displayed() {
 const {left,right,matched}=experiment;
 return matched&&basis==='excess'?experiment.excess:{left,right,excess:false};
}
function tipSeries(metrics) {
 let atSeam=false;
 return metrics.map(({xCm})=>{
  if(!Number.isFinite(xCm))atSeam=true;
  return atSeam?NaN:xCm;
 });
}
function frontTracks(cfg,left,bench,other) {
 if(cfg.shape!=='cap')return null;
 const measure=run=>run.frames.map(frame=>Film.frontMetrics(frame,run.n));
 const flat=measure(bench),exact=flat.map((_,k)=>Film.exactRadiusCm(cfg,k/(flat.length-1)));
 const tip=tipSeries(left===bench?flat:measure(left));
 const ref=other?tipSeries(measure(other)):cfg.angle?tipSeries(flat):exact.map(r=>6+r);
 return {tip,ref,radius:flat.map(m=>m.radiusCm),exact};
}
function drawFront(k,T) {
 const {tracks,cfg,b,c}=experiment;
 $('frontPanel').hidden=!tracks;
 if(!tracks||!$('traceDetails').open)return;
 const {tip,ref,radius,exact}=tracks;
 const cmp=c==='grid'?'B · '+b.n+'²':c==='parameters'?'B · '+b.angle+'°':
  cfg.angle?L('기준 0°','Reference 0°'):L('수평면 정확해','Flat exact');
 const val=v=>Number.isFinite(v)?v.toFixed(3)+'&nbsp;cm':'—';
 $('trackingTime').textContent=T+' s';
 $('tipTitle').innerHTML=L('오른쪽 전선 위치','Rightmost front')+'<br><strong>'+cfg.angle+'° · '+cfg.n+'²　'+val(tip[k])+'</strong>　<span>╌╌ '+cmp+'　'+val(ref[k])+'</span>';
 $('radiusTitle').innerHTML=L('수평면 등가 반경','Flat equivalent radius')+' · '+L('상대차 ','gap ')+pct(Math.abs(radius[k]/exact[k]-1))+'<br><strong>FVM　'+val(radius[k])+'</strong>　<span>╌╌ '+L('정확해','Exact')+'　'+val(exact[k])+'</span>';
 const trace=(id,values,reference,quantity)=>Plots.draw($(id),{type:'trace',values,reference,quantity,n:values.length,index:k,lang});
 trace('tipPlot',tip,ref,'X');
 trace('radiusPlot',radius,exact,'rₑ');
 $('frontNote').textContent=L('그림 A의 전선은 두께 0.08 mm 이상인 맨 오른쪽 셀의 끝으로 잡고 주기 경계에 닿으면 추적을 멈춘다. 수평면 검산은 같은 격자·동점도·초기 반경으로 계산한다. 기준 두께 이상의 면적을 원으로 환산한 반경과 같은 기준의 해석 반경을 비교한다. 셀을 세는 오차도 포함된다.','The tip of A uses the right face of the last cell at or above 0.08 mm. Tracking stops at a periodic seam. The flat test matches grid, viscosity and initial radius. We convert area above the same threshold to a circular radius and compare it with the analytic contour radius. Cell counting contributes to the gap.');
}
function historyInfo(sampled) {
 $('historyNote').hidden=view!=='history';
 if(view!=='history')return;
 if(!sampled){
  $('historyNote').textContent=L('각 그래프는 해당 시각과 초기 시각의 체적 상대 변화량 |V/V₀ − 1|을 나타낸다. 세로축 배율은 그래프마다 다를 수 있다.','Each panel shows |V/V₀ − 1| relative to its own initial volume. Vertical scales may differ.');
  return;
 }
 const {volume,drift}=experiment.samples;
 const exact=160*3*Math.PI*experiment.cfg.radius**2/4;
 $('historyNote').textContent=L('수평면 정확해 B의 연속 체적은 '+exact.toFixed(5)+' mL로 일정하다. 주황 점선은 상대 변화 0이다. 움직이는 경계를 셀 중심에서 표본 적분하면 초기 '+volume.toFixed(5)+' mL에서 최대 '+(100*drift).toFixed(3)+'% 변한다. 두 그래프의 세로축 배율이 다르다.','The exact continuous volume of B stays at '+exact.toFixed(5)+' mL. The dashed orange line marks zero drift. Sampling a moving edge at cell centers gives an initial '+volume.toFixed(5)+' mL and peak drift of '+(100*drift).toFixed(3)+'%. Note the separate axis scales.');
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
   const matched=c==='shapes'&&[cfg.shape,b.shape].sort().join(',')==='prewet,tail';
   if(!matched)basis='total';
   const excess=matched?{left:excessRun(left,cfg.shape),right:excessRun(right,b.shape),excess:true}:null;
   const tracks=frontTracks(cfg,left,bench,c==='grid'||c==='parameters'?right:null);
   const samples=c==='exact'?volumeStats(right):null;
   experiment={cfg,b,left,right,c,error,tracks,matched,excess,samples,elapsed:performance.now()-started,pred:!!prediction&&c==='ai'};
   $('play').disabled=$('save').disabled=false;showRun();draw();if(restart)$('play').click();
  }catch(e){if(ticket===job){$('status').textContent=e.message;$('compareNote').textContent=e.message}}
  finally{if(ticket===job&&worker){worker.terminate();worker=null}}
 },delay);
}
function showRun(){
 const {cfg,c,error,elapsed,pred,matched}=experiment;
 const {left,excess}=displayed();
 $('basisPanel').hidden=!matched;
 buttons('basis',basis);
 $('basisNote').textContent=excess?L('두께 dₑ = d − 바탕막을 비교한다. 0.08 mm 선은 초과 두께 기준이다. 화살표와 저장 데이터에는 전체 두께를 쓴다.','Compare excess dₑ = d − base. The 0.08 mm contour uses excess thickness. Arrows and downloads use total thickness.'):L('전체 두께 d에는 균일막 차이 0.4 mm가 포함된다. 초과 두께로 전환하면 처음에는 두 봉우리가 일치한다.','Total d includes a 0.4 mm difference in base thickness. Switch to excess to match the initial profiles.');
 $('basis').setAttribute('aria-label',L('비교할 두께','Thickness basis'));
 $('front').nextElementSibling.textContent=excess?L('초과 두께 0.08 mm','Excess 0.08 mm'):tr('front');
 $('status').parentElement.classList.remove('pending');
 $('status').textContent=cfg.n+'²   ·   '+left.steps+L(' 스텝',' steps')+'   ·   '+Math.round(elapsed)+' ms';
 const volume=160*left.frames[0].reduce((s,v)=>s+v,0)/cfg.n**2;
 $('coeffs').textContent=L('무차원 이류 A = ','Scaled advection A = ')+left.A.toFixed(4)+L(' · 확산 B = ',' · diffusion B = ')+left.B.toFixed(5);
 const notes=matched?
  [L('바탕막은 무엇을 바꿀까?','What does the base change?'),L('같은 봉우리에 0.4 mm 막을 더했다. 초과 두께를 선택하고 0초로 돌리면 두 분포가 겹친다.','Only the base film differs by 0.4 mm. Choose excess thickness and rewind to see identical starting profiles.')]:
  c==='exact'?[L('얼마나 정확할까?','How close is the solution?'),L('단면에서 계산값과 정확해를 비교해 보자. 가장자리에서 두께가 급격히 변한다.','Compare the computed and exact profiles. Thickness changes fastest near the edge.')]:
  c==='grid'?[L('격자를 바꾸면?','Changing the grid'),L('격자 간 차이는 해상도에 따른 민감도를 보여 준다. 두 계산 모두 근삿값이다.','The gap measures sensitivity to resolution. Both fields are numerical approximations.')]:
  cfg.angle?[L('왜 앞쪽이 가팔라질까?','Why does the front steepen?'),L('오른쪽이 내리막이다. 두꺼운 액체가 더 빠르게 흘러 앞쪽의 얇은 부분을 따라잡는다.','The plane slopes down to the right. Thicker liquid moves faster and catches up with the thinner front.')]:
  [L('수평면의 퍼짐','Spreading on a flat bed'),L('내리막 이류가 사라진다. 두께 차이에 따른 압력 차가 액체를 퍼뜨린다.','Downhill advection vanishes. Pressure differences spread the liquid.')];
 $('question').textContent=notes[0];$('interpret').textContent=notes[1];
 const measures=[[excess?L('초기 초과 체적','Initial excess volume'):L('초기 체적','Initial volume'),volume.toFixed(3),'mL'],
 [L('최대 체적 상대오차','Max volume drift'),fmt(left.drift),''],
 [excess?L('최소 초과 두께','Min. excess'):L('최소 두께','Minimum thickness'),(Math.abs(left.min)<1e-12?0:left.min*4).toFixed(3),'mm'],
 [L('수평면 상대 L₂ · 10초','Flat L₂ · 10 s'),pct(error),'']];
 const tip=!!experiment.tracks;
 if(tip)measures[0]=[L('A 전선 위치 X','A front X'),'—','cm'];
 measures[1][0]=L('A 최대 체적 상대 변화','A max volume drift');
 measures[3][0]=L('수평면 오차 L₂ · 10초','Flat L₂ error · 10 s');
 $('diagnostics').innerHTML=measures.map(([a,v,u],i)=>'<div><span>'+a+'</span><b><strong'+(tip&&i===0?' id="liveTip"':'')+'>'+v+'</strong> <small>'+u+'</small></b></div>').join('');
 $('diagnosticHelp').textContent=(tip?L('전선은 0.08 mm 이상인 마지막 셀의 오른쪽 끝이다. ','The front uses the last cell face at or above 0.08 mm. '):excess?L('A는 초과 두께 기준이다. ','A uses excess thickness. '):'')+
  L('수평면 오차는 같은 설정의 원형 액막을 정확해와 비교한 값이다.','The flat check compares a separate circular film with its exact solution.');
 $('coeffs').textContent+=L(' · 초기 체적 ',' · initial volume ')+volume.toFixed(3)+' mL';
 if(c==='ai'&&!pred)$('aiNote').textContent=L('아직 예측값이 없어 수평면 FVM을 표시한다.','Showing flat FVM until a prediction is loaded.');
}
function labelRun(o){return nameOf('shape',o.shape)+' · '+o.angle+'° · '+o.n+'²'+(experiment?.c==='parameters'?' · '+o.nu+' mm²/s':'')}
function paint(canvas,run,more={}){
 if(!canvas.clientWidth||!canvas.clientHeight)return;
 const k=num('time');
 Plots.draw(canvas,{...run,type:view,values:run.frames[k],excess:displayed().excess,index:k,mode:'field',vmax:1,slice:num('slice'),lang,yaw,pitch,
 front:$('front').checked,contours:$('contours').checked,vectors:$('vectors').checked,...more});
}
function draw(){
 if(!experiment)return;
 const {cfg,b,c,pred}=experiment,{left,right,excess}=displayed(), f=num('time'),T=(f/4).toFixed(2);
 const profile=view==='profile',delta=view==='difference',wide=profile||delta;
 const captionA=labelRun(cfg),captionB=c==='exact'?L('수평면 해석해','Flat exact solution'):pred?L('불러온 예측','Imported prediction'):labelRun(b);
 if(experiment.tracks){
  const xTip=experiment.tracks.tip[f];
  $('liveTip').textContent=Number.isFinite(xTip)?xTip.toFixed(3):'—';
 }
 drawFront(f,T);historyInfo(c==='exact');
 $('clock').textContent=T+' s';$('sliceV').textContent=(num('slice')*20).toFixed(1)+' cm';
 $('charts').className=wide?'wide':view==='surface'?'orbit':'';
 $('mobileFields').hidden=wide;
 const second=$('charts').hasAttribute('data-second');
 [...$('mobileFields').children].forEach((btn,i)=>{
  btn.textContent=i?'B · '+(c==='exact'?L('정확해','Exact'):pred?L('예측','Prediction'):c==='grid'?b.n+'²':c==='shapes'?nameOf('shape',b.shape):b.angle+'°'):'A · '+(c==='grid'?cfg.n+'²':c==='shapes'?nameOf('shape',cfg.shape):cfg.angle+'°');
  btn.setAttribute('aria-pressed',i===Number(second));
 });
 $('options').hidden=view!=='map';$('slicer').hidden=!(profile||view==='time');$('surfaceNote').hidden=view!=='surface';
 $('caption1').innerHTML=wide?(profile?'<b>A</b>'+captionA+' &nbsp; / &nbsp; <span style="color:#ffbf77">B ╌╌ </span>'+captionB:'<b>A − B</b>'+(excess?L('초과 두께 차이','Excess difference'):L('두께 차이','Thickness difference'))+' · '+T+' s'):'<b>A</b>'+captionA;
 $('caption2').innerHTML='<b>B</b>'+captionB+(view==='history'&&c==='exact'?L(' · 셀 중심 표본',' · cell-center samples'):'');
 const x=left.frames[f], y=projected(right.frames[f],right.n,left.n);
 if(delta){
   let max=1e-9;const dif=x.map((v,i)=>{const d=v-y[i];max=Math.max(max,Math.abs(d));return d});
   paint($('plot1'),left,{type:'map',mode:'difference',values:dif,vmax:max<1e-8?.01:max});
 }else if(profile)paint($('plot1'),left,{refValues:y});
 else {
   paint($('plot1'),left,{physical:experiment.left.frames[f]});
   paint($('plot2'),right,{physical:experiment.right.frames[f],sampled:c==='exact'});
 }
 const rel=gap(x,y,pred?x:y);
 const measure=c==='exact'?L('해석해 대비 상대 오차','Relative error vs exact'):
  c==='grid'?L('격자 간 상대 차이','Relative grid gap'):
  pred?L('수치해 대비 예측 상대 오차','Prediction error vs FVM'):
  excess?L('조건 간 상대 차이 · 초과 두께','Across conditions · excess'):
  L('조건 간 상대 차이 · 전체 두께','Across conditions · total');
 const readout=measure+'　L₂ '+(Number.isFinite(rel)?pct(rel):'—');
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
$('compareFlat').onclick=()=>{resetPreset('flat');$('time').value=40;$('lab').scrollIntoView()};
$('basis').onclick=e=>{
 const btn=e.target.closest('button');
 if(!btn||!experiment?.matched)return;
 basis=btn.dataset.key;showRun();draw();
};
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
  const {left,right,excess}=displayed(),run=id==='plot1'?left:right,n=run.n;
  const value=run.frames[num('time')][Math.min(n-1,Math.floor(uv.y*n))*n+Math.min(n-1,Math.floor(uv.x*n))];
  $('readout').textContent=(id==='plot1'?'A':'B')+'   X = '+(uv.x*20).toFixed(2)+' cm   Y = '+(uv.y*20).toFixed(2)+' cm    '+(excess?'dₑ':'d')+' = '+(4*value).toFixed(4)+' mm';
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
$('traceDetails').ontoggle=()=>{if($('traceDetails').open)draw()};
$('mobileFields').onclick=e=>{
 const btn=e.target.closest('button');
 if(!btn)return;
 $('charts').toggleAttribute('data-second',btn===$('mobileFields').lastElementChild);
 draw();
};
for(const [anchor,details] of [['#checks','checkDetails'],['#model','equationDetails']]){
 document.querySelector('nav a[href="'+anchor+'"]').onclick=()=>{$(details).open=true};
}
window.addEventListener('resize',draw);
language();resetPreset('base');
