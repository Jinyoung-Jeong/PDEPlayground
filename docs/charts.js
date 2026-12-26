// AI use: OpenAI Codex assisted in writing and testing this plot renderer.
// All numerical inputs are dimensionless cell averages, with y increasing upwards.
// Only the axes and colour keys convert to 20 cm × 20 cm, 4 mm and 10 s.
(() => {
  'use strict';
  const L = 20, H = 4, T = 10;
  const ink = '#e1eff6', muted = '#abc5d5', base = '#0b2035';
  const teal = '#5fe2d0', orange = '#ffbd74', white = '#f8fff5';
  const positions = new WeakMap(), textures = new WeakMap();
  const clamp = (x, m = 1) => Math.min(m, Math.max(0, x));
  const lerp = (a, b, t) => a + (b - a) * t;

  // Fixed palettes keep the same thickness the same colour at every instant.
  function palette(stops) {
    const p = stops.map(s => [0, 2, 4].map(i => parseInt(s.slice(i, i + 2), 16)));
    return Array.from({length: 513}, (_, k) => {
      const x = k * (p.length - 1) / 512, i = Math.min(p.length - 2, Math.floor(x));
      return p[i].map((v, j) => Math.round(lerp(v, p[i + 1][j], x - i)));
    });
  }
  const ocean = palette(['113652','075579','046e89','058994','0cb198','49d39d','94e6a0','d4ef91','ffeb88','ffb85e','fa793a']);
  const contrast = palette(['a8f6ff','59c6f4','338cd1','285382','132f4a','753e4d','c85b45','ff9d5c','ffe48d']);
  function key(v, max, signed) {
    return Math.round(clamp(signed ? 0.5 + 0.5 * v / max : v / max) * 512);
  }
  const css = a => 'rgb(' + a.join(',') + ')';
  function color(v, vmax = 1, mode = 'field') {
    const signed = mode !== 'field';
    return css((signed ? contrast : ocean)[key(v, vmax || 1, signed)]);
  }
  function format(v) {
    const a = Math.abs(v);
    if (!a) return '0';
    return a < 0.001 ? v.toExponential(1).replace('.0e', 'e') : String(+v.toPrecision(3));
  }
  function line(ctx, x1, y1, x2, y2, stroke, width = 1) {
    ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2);
    ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke();
  }
  function label(ctx, str, x, y, size, col = muted, align = 'center', angle = 0, weight = 500) {
    ctx.save();
    ctx.translate(x,y); if (angle) ctx.rotate(angle);
    ctx.font = weight + ' ' + size + 'px "Segoe UI", "Malgun Gothic", sans-serif';
    ctx.textAlign = align; ctx.textBaseline = 'middle'; ctx.fillStyle = col;
    ctx.fillText(str, 0, 0); ctx.restore();
  }
  function range(values) {
    let v = 0;
    for (const x of values) v = Math.max(v, Math.abs(x));
    return v || 1;
  }
  function geometry(w, h, o) {
    const tight = w < 365 || h < 292, fs = tight ? 10 : 11.5;
    const isMap = o.type === 'map', scalar = isMap || o.type === 'time';
    const wideKey = o.vmax < 0.1 || o.signed || o.excess;
    const left = (tight ? 39 : 45) + (scalar ? 0 : o.type === 'history' ? 11 : wideKey ? 25 : 10);
    const right = scalar ? (tight ? 54 : 66) + (wideKey ? 15 : 0) : 16;
    const top = isMap ? 18 : o.type === 'history' ? 15 : 29;
    const bottom = tight ? 36 : 42;
    let W = w - left - right, D = h - top - bottom;
    if (isMap) W = D = Math.min(W,D);
    const x = Math.round(left + (w - left - right - W) / 2);
    const y = Math.round(top + (h - top - bottom - D) / 2);
    return {x,y,W,D,w,h,fs,tight};
  }
  function axis(ctx, g, xtitle, ytitle, xmax, ymin, ymax, overlay) {
    const {x,y,W,D,fs,tight} = g;
    ctx.strokeStyle = '#7b9fb377'; ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, W - 1, D - 1);
    for (let k = 0; k <= 4; ++k) {
      const a = x + k * W / 4, b = y + (4 - k) * D / 4;
      if (k > 0 && k < 4) {
        const c = overlay ? '#d1f3ff1b' : '#89aec42b';
        line(ctx, a,y,a,y+D,c); line(ctx,x,b,x+W,b,c);
      }
      line(ctx,a,y+D,a,y+D+3,'#88a8bb');
      line(ctx,x-3,b,x,b,'#88a8bb');
      label(ctx,format(k*xmax/4),a,y+D+12,fs);
      label(ctx,format(lerp(ymin,ymax,k/4)),x-6,b,fs,muted,'right');
    }
    label(ctx,xtitle,x+W/2,y+D+(tight ? 27 : 30),fs+1,ink,'center',0,600);
    label(ctx,ytitle,overlay ? x - (tight ? 30 : 34) : (tight ? 10 : 12),
      y+D/2,fs+1,ink,'center',-Math.PI/2,600);
  }
  function colorbar(ctx,g,o) {
    const {x,y,W,D,fs,tight} = g;
    const sx = x + W + (tight ? 11 : 16), sy = y + 17;
    const w = tight ? 8 : 10, len = D - 19, ramp = ctx.createLinearGradient(0,sy+len,0,sy);
    for (let k = 0; k <= 512; k += 8) ramp.addColorStop(k/512,css(o.lut[k]));
    ctx.fillStyle = ramp; ctx.fillRect(sx,sy,w,len);
    ctx.lineWidth = 0.75; ctx.strokeStyle = '#e5f8ff40'; ctx.strokeRect(sx,sy,w,len);
    label(ctx,(o.signed ? 'Δ' : '') + (o.excess ? 'dₑ' : 'd') + ' (mm)',sx-3,sy-13,fs,ink,'left',0,600);
    for (let i = 0; i <= 4; ++i) {
      const b = sy + len*(1-i/4);
      const value = H * o.vmax * (o.signed ? i/2-1 : i/4);
      line(ctx,sx+w,b,sx+w+3,b,'#94b2c3');
      label(ctx,format(value),sx+w+6,b,fs,muted,'left');
    }
  }

  // The data texture has one pixel per control volume and one row per frame
  // for the x–t diagram. Keep the displayed map square for correct distances.
  function field(ctx,g,o) {
    const {x,y,W,D} = g, {n,frames,values,vmax,signed,lut} = o;
    const time = o.type === 'time', rows = time ? frames.length : n;
    let buf = textures.get(ctx.canvas);
    if (!buf || buf.width !== n || buf.height !== rows) {
      buf = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(n, rows) : document.createElement('canvas');
      buf.width = n; buf.height = rows; textures.set(ctx.canvas,buf);
    }
    const dst = buf.getContext('2d'), img = dst.createImageData(n,rows);
    let k = 0;
    for (let j = rows - 1; j >= 0; --j) {
      const a = time ? frames[j] : values;
      const start = (time ? o.row : j)*n, upper = Math.min(start+n, (n-1)*n);
      for (let i = 0; i < n; ++i) {
        const v = time ? lerp(a[start+i],a[upper+i],o.fraction) : a[start+i];
        const rgb = lut[key(v,vmax,signed)];
        img.data[k++] = rgb[0]; img.data[k++] = rgb[1]; img.data[k++] = rgb[2]; img.data[k++] = 255;
      }
    }
    dst.putImageData(img,0,0); ctx.imageSmoothingEnabled = true;
    if (time && rows > 1) {
      // First and last samples are at t = 0 and T, not half a frame inside.
      ctx.drawImage(buf,0,0.5,n,rows-1,x,y,W,D);
    } else ctx.drawImage(buf,x,y,W,D);
  }

  // Marching squares joins interpolated threshold crossings on the centre grid.
  function isoline(ctx,g,o,z,edge) {
    const {n,values:a} = o, {x,y,W,D} = g;
    ctx.beginPath();
    for (let j = 0; j < n-1; ++j) for (let i = 0; i < n-1; ++i) {
      const k = i + j*n, l = a[k], r = a[k+1], b = a[k+n+1], d = a[k+n];
      const code = +(l>=z) + 2*(r>=z) + 4*(b>=z) + 8*(d>=z);
      if (!code || code === 15) continue;
      const sx = x + W*(i+0.5)/n, sy = y+D-D*(j+0.5)/n, s = W/n;
      const pts = [];
      if ((l>=z)!==(r>=z)) pts.push([sx+s*(z-l)/(r-l),sy]);
      if ((r>=z)!==(b>=z)) pts.push([sx+s,sy-s*(z-r)/(b-r)]);
      if ((b>=z)!==(d>=z)) pts.push([sx+s*(z-d)/(b-d),sy-s]);
      if ((d>=z)!==(l>=z)) pts.push([sx,sy-s*(z-l)/(d-l)]);
      if (pts.length === 4 && ((l+r+b+d)/4 >= z) !== (l >= z)) pts.push(pts.shift());
      for (let m=0; m<pts.length; m+=2) {
        ctx.moveTo(...pts[m]); ctx.lineTo(...pts[m+1]);
      }
    }
    ctx.strokeStyle = edge ? '#0622379e' : '#043044b0'; ctx.lineWidth = edge ? 3 : 1.4; ctx.stroke();
    ctx.strokeStyle = edge ? white : '#faffd8a8'; ctx.lineWidth = edge ? 1.3 : 0.7; ctx.stroke();
  }
  function arrows(ctx,g,o) {
    const {x,y,W,D} = g, {n,A,B} = o;
    // The base film still participates in the physical flow in excess view.
    const a = o.physical || o.values;
    const cells = Math.max(6,Math.floor(W/20)), spacing = W/cells, arrows = [];
    let peak = 0;
    for(let j=0;j<cells;++j) for(let i=0;i<cells;++i) {
      const ix = Math.floor((i+0.5)*n/cells), iy = Math.floor((j+0.5)*n/cells);
      const k = ix+n*iy, h = a[k];
      if (h <= 0.02) continue;
      const dx = (a[iy*n+(ix+1)%n]-a[iy*n+(ix+n-1)%n])*n/2;
      const dy = (a[ix+(iy+1)%n*n]-a[ix+(iy+n-1)%n*n])*n/2;
      const u = h*h*(A-B*dx), v = h*h*(-B*dy), speed = Math.hypot(u,v);
      if (speed < 1e-12) continue;
      peak = Math.max(peak,speed);
      arrows.push([x+W*(ix+0.5)/n,y+D-D*(iy+0.5)/n,u/speed,-v/speed,speed]);
    }
    ctx.beginPath();
    for(const [cx,cy,u,v,speed] of arrows) {
      const l = spacing*(0.27+0.49*Math.sqrt(speed/peak)), head = Math.min(3.4,l*0.36);
      const tx=cx+u*l/2, ty=cy+v*l/2;
      ctx.moveTo(cx-u*l/2,cy-v*l/2); ctx.lineTo(tx,ty);
      ctx.moveTo(tx-head*(u+0.65*v),ty-head*(v-0.65*u)); ctx.lineTo(tx,ty);
      ctx.lineTo(tx-head*(u-0.65*v),ty-head*(v+0.65*u));
    }
    ctx.lineWidth=3.1; ctx.strokeStyle='#0b233bb8'; ctx.stroke();
    ctx.lineWidth=1.3; ctx.strokeStyle=white; ctx.stroke();
  }
  function series(ctx,g,o) {
    const {x,y,W,D,fs} = g, {values,frames,n,row} = o;
    const history = o.type === 'history', second = !history && o.refValues;
    let samples, ymax, ymin = 0, title;
    const cut = z => {
      if (z.length === n) return z;
      const lower=row*n, upper=Math.min(row+1,n-1)*n;
      return Array.from({length:n},(_,i)=>lerp(z[lower+i],z[upper+i],o.fraction));
    };
    if (history) {
      // Use the solver's exact summation and normalization order at roundoff scale.
      const volume = a => a.reduce((s,v)=>s+v,0)/(n*n);
      const v0 = volume(frames[0]);
      samples = frames.map(a=>v0 ? Math.abs(volume(a)/v0-1) : 0);
      const peak = Math.max(...samples), exponent = peak > 0 ? Math.floor(Math.log10(peak)) : 0;
      const factor = 10**exponent;
      samples = samples.map(v=>v/factor);
      ymax = Math.max(1,Math.ceil(1.05*peak/factor));
      const power = String(exponent).split('').map(t=>t==='-'?'⁻':'⁰¹²³⁴⁵⁶⁷⁸⁹'[+t]).join('');
      title = (o.sampled ? (o.lang==='ko' ? '표본 체적 상대 변화' : 'Sample |ΔV| / V₀') : (o.lang==='ko' ? '체적 상대 변화' : '|ΔV| / V₀'))+(exponent ? '  (×10'+power+')' : '');
    } else {
      samples = Array.from(cut(values),v=>v*H);
      ymax = o.vmax*H;
      ymin = o.signed ? -ymax : 0;
      title = (o.signed ? 'Δ' : '') + (o.excess ? 'dₑ' : 'd') + ' (mm)';
    }
    const xp = (i,len)=>x+W*(history ? i/(len-1) : (i+0.5)/len);
    const yp = v=>y+D*(ymax-v)/(ymax-ymin);
    axis(ctx,g,history?(o.lang==='ko'?'시간 (s)':'Time (s)'):'X (cm)',title,history?T:L,ymin,ymax,false);
    ctx.save();
    ctx.beginPath(); ctx.rect(x-1,y-1,W+2,D+2); ctx.clip();
    if (o.signed && !history) line(ctx,x,yp(0),x+W,yp(0),'#aac8d193');
    function path(arr) {
      ctx.beginPath();
      for(let k=0;k<arr.length;++k) ctx.lineTo(xp(k,arr.length),yp(arr[k]));
    }
    path(samples);
    ctx.lineTo(xp(samples.length-1,samples.length),yp(0));
    ctx.lineTo(xp(0,samples.length),yp(0)); ctx.closePath();
    const grad = ctx.createLinearGradient(0,y,0,y+D);
    grad.addColorStop(0,'#2edcca5c'); grad.addColorStop(1,'#20c2b913');
    ctx.fillStyle=grad; ctx.fill();
    path(samples); ctx.lineWidth=2.25; ctx.strokeStyle=teal; ctx.stroke();
    if (second) {
      path(Array.from(cut(second),v=>v*H));
      ctx.setLineDash([6,4]); ctx.lineWidth=1.9; ctx.strokeStyle=orange; ctx.stroke();
      ctx.setLineDash([]);
    }
    if (history) {
      if(o.sampled) {
        // The continuous solution conserves the initial volume exactly.
        ctx.setLineDash([5,4]); line(ctx,x,y+D,x+W,y+D,orange,2); ctx.setLineDash([]);
      }
      const sx=xp(o.index,samples.length),sy=yp(samples[o.index]);
      line(ctx,sx,y,sx,y+D,'#ffca83bb',1.25);
      ctx.beginPath();ctx.arc(sx,sy,3.5,0,Math.PI*2);
      ctx.fillStyle=orange;ctx.fill();
    }
    ctx.restore();
    if(!history) label(ctx,'Y = '+format(o.slice*L)+' cm',x+W,y-15,fs,muted,'right');
  }

  // Orthographic projection. Sorting both lattice directions from far to near
  // is sufficient for a single-valued surface viewed from above.
  function surface(ctx,g,o) {
    const {w,h,fs,tight} = g, {n,values,vmax,signed,lut} = o;
    const yaw = o.yaw ?? -0.64, pitch = Math.min(1.45,Math.max(0.12,o.pitch ?? 0.55));
    const s = Math.sin(yaw), c = Math.cos(yaw), up = Math.sin(pitch), zenith = Math.cos(pitch);
    const breadth = Math.abs(s)+Math.abs(c), lift = signed ? 0.24 : 0.42;
    const elev = lift*zenith, extent = breadth*up + elev*(signed?2:1);
    const right = (tight ? 54 : 66) + (signed ? 15 : 0);
    const scale = Math.min((w-right-68)/breadth,(h-56)/extent);
    const ox = (w-right)/2, oy = (h-20)/2 + (signed ? 0 : elev*scale/2);
    const point = (x,y,z) => [ox+scale*(x*c+y*s),oy-scale*((-x*s+y*c)*up+z*elev)];
    const backX = s>0 ? -0.5 : 0.5, backY = c>0 ? 0.5 : -0.5;
    const baseZ = 0, count = Math.min(n,84), stride=count+1;
    const X = new Float64Array(stride**2), Y = new Float64Array(stride**2);
    const Z = new Float64Array(stride**2);
    // Interpolate from centre samples to mesh nodes, retaining full edge cells.
    for(let j=0;j<=count;++j) for(let i=0;i<=count;++i) {
      const a=backX*(1-2*i/count), b=backY*(1-2*j/count), k=i+j*stride;
      const xi=clamp((a+0.5)*n-0.5,n-1), yi=clamp((b+0.5)*n-0.5,n-1);
      const l=Math.floor(xi), r=Math.min(n-1,l+1), lo=Math.floor(yi)*n, hi=Math.min((n-1)*n,lo+n);
      const z=lerp(lerp(values[lo+l],values[lo+r],xi-l),lerp(values[hi+l],values[hi+r],xi-l),yi-lo/n);
      Z[k]=z/vmax;
      X[k]=ox+scale*(a*c+b*s);
      Y[k]=oy-scale*((-a*s+b*c)*up+elev*Z[k]);
    }
    const palette = lut.map(css);
    ctx.save();ctx.lineJoin='round';
    for(let j=0;j<count;++j) for(let i=0;i<count;++i) {
      const k=i+j*stride, r=k+1, t=k+stride, b=t+1;
      const avg=(Z[k]+Z[r]+Z[t]+Z[b])/4;
      ctx.beginPath();ctx.moveTo(X[k],Y[k]);ctx.lineTo(X[r],Y[r]);
      ctx.lineTo(X[b],Y[b]);ctx.lineTo(X[t],Y[t]);ctx.closePath();
      ctx.fillStyle=ctx.strokeStyle=palette[key(avg,1,signed)];
      ctx.lineWidth=0.9;ctx.stroke();ctx.fill();
      if((i+1)%Math.ceil(count/16)===0 || (j+1)%Math.ceil(count/16)===0){
        ctx.beginPath();ctx.moveTo(X[b],Y[b]);
        if ((i+1)%Math.ceil(count/16)===0) ctx.lineTo(X[r],Y[r]);
        ctx.moveTo(X[b],Y[b]);
        if ((j+1)%Math.ceil(count/16)===0) ctx.lineTo(X[t],Y[t]);
        ctx.lineWidth=0.7;ctx.strokeStyle=Math.abs(avg)>0.04?'#052f4577':'#689aba47';ctx.stroke();
      }
    }
    ctx.restore();
    // Put the two coordinate axes on the near edges so that the labels remain
    // outside the estimate even after the viewer rotates it by half a turn.
    function edge(axisX) {
      const project = a => axisX ? point(a,-backY,baseZ) : point(-backX,a,baseZ);
      const start=project(-0.5), end=project(0.5), dx=end[0]-start[0],dy=end[1]-start[1];
      const len=Math.hypot(dx,dy);
      const m=project(0), centre=point(0,0,baseZ);
      const direction = -dy*(m[0]-centre[0])+dx*(m[1]-centre[1])>0 ? 1 : -1;
      const nx = -dy*direction/len, ny = dx*direction/len;
      line(ctx,...start,...end,'#a7c8d5a3');
      for(const f of [0,0.5,1]) {
        const [x,y]=project(f-0.5);
        line(ctx,x,y,x+3*nx,y+3*ny,'#a7c8d5a3');
        const near = axisX ? f-0.5===-backX : f-0.5===-backY;
        if (!near && len>68) label(ctx,String(f*L),x+11*nx,y+11*ny,fs,muted);
      }
      let angle = Math.atan2(dy,dx);
      if(angle>Math.PI/2) angle-=Math.PI;
      if(angle< -Math.PI/2) angle+=Math.PI;
      const gap=len>68?25:13;
      label(ctx,(axisX?'X':'Y')+' (cm)',m[0]+gap*nx,m[1]+gap*ny,fs+0.5,ink,'center',angle,600);
    }
    edge(true);edge(false);
    if (scale>110) {
      const [x,y]=point(-backX,-backY,baseZ);
      label(ctx,'('+String(-backX>0?L:0)+', '+String(-backY>0?L:0)+')',x,y+13,fs-0.5,muted);
    }
    colorbar(ctx,{...g,x:0,W:w-right-2,y:Math.round(h*0.14),D:Math.round(h*0.72)},o);
  }

  // Histories use the same 41 time samples as the slider. Truncate a tip
  // track when the film reaches either seam of the periodic square.
  function trace(ctx,g,o) {
    const {x,y,W,D} = g, {values,reference,index} = o;
    const vals = [...values,...reference].filter(Number.isFinite);
    if (!vals.length) return;
    const lo = Math.min(...vals), hi = Math.max(...vals);
    const pad = Math.max(.025,(hi-lo)*.08);
    const min = Math.floor((lo-pad)*10)/10, max = Math.ceil((hi+pad)*10)/10;
    const xp = k=>x+W*k/(values.length-1), yp = v=>y+D*(max-v)/(max-min);
    axis(ctx,g,o.lang==='ko'?'시간 (s)':'Time (s)',o.quantity+' (cm)',T,min,max,false);
    const path = (a,c,dash) => {
      ctx.beginPath();
      for(let k=0; k<a.length && Number.isFinite(a[k]); k++) ctx.lineTo(xp(k),yp(a[k]));
      ctx.setLineDash(dash); ctx.lineWidth=2; ctx.strokeStyle=c; ctx.stroke(); ctx.setLineDash([]);
      if(Number.isFinite(a[index])){
        ctx.beginPath(); ctx.arc(xp(index),yp(a[index]),3.4,0,2*Math.PI);
        ctx.fillStyle=c; ctx.fill();
      }
    };
    line(ctx,xp(index),y,xp(index),y+D,'#f4f9ff99',1.1);
    path(values,teal,[]);path(reference,orange,[6,5]);
  }
  function draw(canvas,options) {
    const o = {type:'map',lang:'en',mode:'field',slice:0.5,index:0,A:0,B:0,...options};
    o.values ??= o.frames[o.index];
    o.n ??= Math.round(Math.sqrt(o.values.length));
    o.signed = o.mode==='error'||o.mode==='difference';
    o.lut = o.signed ? contrast : ocean;
    if (!(o.vmax>0)) o.vmax = o.signed ? range(o.values) : Math.max(1,range(o.values));
    // Interpolate between the two adjacent cell centres for the selected y.
    o.slice=clamp(o.slice);
    const sample=clamp(o.slice*o.n-0.5,o.n-1);
    o.row=Math.floor(sample); o.fraction=sample-o.row;
    const force=o.forceSize, dpr=force ? (force.dpr||1) : (globalThis.devicePixelRatio||1);
    const w = Math.round(force ? (force.width??force.w??force[0]??canvas.width) : (canvas.clientWidth||canvas.width));
    const h = Math.round(force ? (force.height??force.h??force[1]??canvas.height) : (canvas.clientHeight||canvas.height));
    if (w<120 || h<100) return;
    const pw = Math.round(w*dpr), ph = Math.round(h*dpr);
    if(canvas.width!==pw) canvas.width=pw;
    if(canvas.height!==ph) canvas.height=ph;
    const ctx=canvas.getContext('2d');
    ctx.save();ctx.setTransform(pw/w,0,0,ph/h,0,0);
    ctx.fillStyle=base;ctx.fillRect(0,0,w,h);
    ctx.lineCap='round';ctx.lineJoin='round';
    const g=geometry(w,h,o), {x,y,W,D,fs}=g;
    positions.delete(canvas);
    if(o.type==='trace') trace(ctx,g,o);
    else if(o.type==='surface') surface(ctx,g,o);
    else if(o.type==='profile'||o.type==='history') series(ctx,g,o);
    else {
      const time = o.type==='time';
      field(ctx,g,o);
      axis(ctx,g,'X (cm)',time?(o.lang==='ko'?'시간 (s)':'Time (s)'):'Y (cm)',L,0,time?T:L,true);
      if(time) {
        const y0=y+D*(1-o.index/(o.frames.length-1));
        line(ctx,x,y0,x+W,y0,'#112c3bb0',3);
        line(ctx,x,y0,x+W,y0,white,1.25);
        label(ctx,'Y = '+format(o.slice*L)+' cm',x,y-14,fs,muted,'left');
        label(ctx,'s = '+format(T*o.index/(o.frames.length-1))+' s',x+W,y-14,fs,ink,'right');
      } else {
        positions.set(canvas,g);
        if(!o.signed) {
          ctx.save();ctx.beginPath();ctx.rect(x,y,W,D);ctx.clip();
          if(o.contours) for(const z of [0.2,0.4,0.6,0.8]) isoline(ctx,g,o,z,false);
          if(o.front) isoline(ctx,g,o,0.02,true);
          if(o.vectors) arrows(ctx,g,o);
          ctx.restore();
        }
      }
      colorbar(ctx,g,o);
    }
    ctx.restore();
  }
  function valueAt(canvas,x,y) {
    const g=positions.get(canvas);
    if (!g) return null;
    const u=(x-g.x)/g.W,v=1-(y-g.y)/g.D;
    return u>=0 && u<=1 && v>=0 && v<=1 ? {x:u,y:v} : null;
  }
  globalThis.Plots={draw,valueAt,color};
})();
