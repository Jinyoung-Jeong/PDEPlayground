'use strict';
let ink='ink',hand=null,sketch;
const paper=$('paper'),ctx=paper.getContext('2d');
function openEditor(){
 pause();const current=readControls();
 sketch=Film.initial({...current,n:128});buttons('tools',ink);redraw();$('editor').showModal();
}
function redraw(){
 const pixels=ctx.createImageData(128,128);
 const palette=Array.from({length:257},(_,i)=>Plots.color(i/256).match(/\d+/g).map(Number));
 for(let j=0;j<128;j++)for(let i=0;i<128;i++){
  const k=4*((127-j)*128+i);
  pixels.data.set(palette[Math.round(sketch[j*128+i]*256)],k);pixels.data[k+3]=255;
 }
 ctx.putImageData(pixels,0,0);
 $('brushV').textContent=(num('brush')*20/128).toFixed(2)+' cm';
 $('intensityV').textContent=(num('intensity')*4).toFixed(1)+' mm';
 $('apply').disabled=!sketch.some(x=>x>1e-6);
}
function dab(x,y){
 const R=num('brush'),h=num('intensity'),span=ink==='gauss'?R*2:R;
 for(let j=Math.floor(y-span);j<=Math.ceil(y+span);j++)for(let i=Math.floor(x-span);i<=Math.ceil(x+span);i++){
  const d=Math.hypot(i+.5-x,j+.5-y)/R;
  const k=((j%128+128)%128)*128+(i%128+128)%128;
  if(ink==='erase'){if(d<1)sketch[k]=0;continue}
  const z=ink==='gauss'?Math.exp(-2*d*d):ink==='cap'?(d<1?1:0):Math.max(0,Math.min(1,(1-d)*3));
  sketch[k]=Math.max(sketch[k],h*z);
 }
}
function stroke(e){
 const r=paper.getBoundingClientRect(),x=Math.max(0,Math.min(128,(e.clientX-r.left)/r.width*128)),y=Math.max(0,Math.min(128,(r.bottom-e.clientY)/r.height*128));
 const [a,b]=hand||[x,y],steps=Math.ceil(Math.hypot(a-x,b-y))+1;
 for(let k=1;k<=steps;k++)dab(a+(x-a)*k/steps,b+(y-b)*k/steps);
 hand=[x,y];redraw();
}
paper.onpointerdown=e=>{paper.setPointerCapture(e.pointerId);stroke(e)};
paper.onpointermove=e=>{if(hand&&['ink','erase'].includes(ink))stroke(e)};
paper.onlostpointercapture=paper.onpointercancel=paper.onpointerup=()=>hand=null;
$('edit').onclick=openEditor;
$('brush').oninput=$('intensity').oninput=redraw;
$('tools').onclick=e=>{if(e.target.dataset.key){ink=e.target.dataset.key;buttons('tools',ink)}};
$('clear').onclick=()=>{sketch.fill(0);redraw()};
$('cancel').onclick=()=>$('editor').close();
$('apply').onclick=()=>{
 custom=sketch.slice();$('editor').close();$('shape').value='custom';selectText('shape2','shape');
 if($('compare').value==='ai')$('compare').value='level';
 $('time').value=0;unselect();schedule(0,true);
};
