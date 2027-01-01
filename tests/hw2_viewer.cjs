// AI assistance: OpenAI Codex. Run after python -B hw2/export_viewer.py.
// node tests/hw2_viewer.cjs [--partial] [--file-only] [--weights]
// Requires Playwright and Chromium. Set CHROME_PATH for a custom executable.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {createHash} = require('node:crypto');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const root = path.resolve(__dirname, '../docs');
const partial = process.argv.includes('--partial');
const fileOnly = process.argv.includes('--file-only');
const requireWeights = process.argv.includes('--weights');
const runtime = path.join(os.homedir(), '.cache', 'codex-runtimes', 'codex-primary-runtime', 'dependencies', 'node');
const {chromium} = require(require.resolve('playwright', {paths:[__dirname, runtime]}));
const executablePath = process.env.CHROME_PATH || [
  chromium.executablePath(),
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'
].find(file => fs.existsSync(file));

function checkOriginalMovies() {
  const hashes=path.resolve(root,'../artifacts/hw2_005/study30/weights/previous_movies_sha256.csv');
  if (!fs.existsSync(hashes)) return;
  const lines=fs.readFileSync(hashes,'utf8').trim().split(/\r?\n/).slice(1);
  assert.equal(lines.length,337);
  for (const line of lines) {
    const [,name,expected]=line.match(/^"([a-z0-9_]+\.js)","([A-F0-9]{64})"$/);
    const file=fs.readFileSync(path.join(root,'hw2-data',name));
    assert.equal(createHash('sha256').update(file).digest('hex').toUpperCase(),expected,name);
  }
}

function serve(req, res) {
  const name = new URL(req.url, 'http://localhost').pathname.slice(1) || 'index.html';
  if (name === 'favicon.ico') return res.writeHead(204).end();
  const file = path.resolve(root, name);
  if (!file.startsWith(root + path.sep)) return res.writeHead(404).end();
  fs.readFile(file, (error, bytes) => {
    if (error) return res.writeHead(404).end();
    const types = {'.js':'text/javascript', '.html':'text/html', '.css':'text/css'};
    res.writeHead(200, {'Content-Type':types[path.extname(file)] + ';charset=utf-8'}).end(bytes);
  });
}

async function check(page, url) {
  const errors = [], requests = [];
  page.setDefaultTimeout(20000);
  page.on('pageerror', e => errors.push(String(e)));
  page.on('console', m => { if (m.type()==='error') errors.push(m.text().slice(0,250)); });
  page.on('request', r => { if (r.url().includes('hw2-data/')) requests.push(r.url().split('/').pop()); });
  await page.goto(url);
  await page.waitForFunction(() => !!experiment && experiment.left.frames.length===41);
  assert.equal(requests.length, 0, 'HW1 must load without the HW2 movies');
  const gaps = await page.evaluate(() => {
    const h=[1,2,3], p=[2,4,6];
    return [gap(h,p,h),gap(p,h,h),gap(h,p)];
  });
  assert.deepEqual(gaps, [1,1,.5], 'FVM must be the denominator in either operand order');
  await page.click('#advanced summary');
  await page.selectOption('#compare','ai');
  await page.waitForFunction(() => experiment.c==='ai');
  const payload = await page.evaluate(() => {
    const {cfg,left}=experiment;
    return JSON.stringify({cfg,format:'pde-playground/film-v1',units:{length_m:.2,height_m:.004,time_s:10},
      frames:left.frames.map(f=>Array.from(f,z=>2*z)),times_s:left.frames.map((_,i)=>i/4)});
  });
  await page.locator('#prediction').setInputFiles({name:'double.json',mimeType:'application/json',buffer:Buffer.from(payload)});
  await page.waitForFunction(() => experiment.pred);
  assert.match(await page.locator('#readout').innerText(), /100\.00%/);
  await page.click('#assignments a:last-child');
  const loaded = () => page.locator('#studyResults').waitFor({state:'visible'});
  const select = async (name, value) => {
    const control = page.locator('#study'+name);
    if (await control.inputValue()!==String(value)) await control.selectOption(String(value));
    await loaded();
  };
  await loaded();
  assert.deepEqual(requests.sort(), ['fvm.js','index.js','mlp_100_17_30000.js']);
  const index = await page.evaluate(() => window.hw2Index);
  const integral = index.runs.filter(r => r.group === 'box');
  const original = index.runs.filter(r => r.pde_weight==null);
  const weighted = index.runs.filter(r => r.pde_weight!=null);
  const comparison = index.weightComparison;
  const previous = path.resolve(root, '../artifacts/hw2_005/study30/weights/previous_index.js');
  const oldIndex = path.resolve(root, '../artifacts/hw2_005/study30/integral/previous_index.js');
  if (requireWeights) assert(comparison && weighted.length===18,'Expected the complete weight sweep');
  if (!partial) {
    assert.equal(index.missing,0);
    assert.equal(original.filter(r=>r.group!=='box').length,39);
    if (fs.existsSync(oldIndex) || integral.length) {
      assert.deepEqual(integral.map(r=>r.seed).sort(),[17,29,43]);
      assert.equal(original.length,42);
      assert.equal(original.flatMap(r=>r.steps).length,336);
      assert.ok(integral.every(r=>r.percent===10 && r.labels===5600 && r.residual==='box' &&
        r.activation==='tanh' && r.updates===30000));
      if (fs.existsSync(oldIndex)) {
        const old = JSON.parse(fs.readFileSync(oldIndex,'utf8').split('window.hw2Index=')[1].trim().slice(0,-1));
        if (!old.missing && old.runs.length===39) assert.deepEqual(original.filter(r=>r.group!=='box'),old.runs);
      }
      assert.ok(index.comparison,'Missing integral summary');
      for (const group of ['hybrid','improved','box']) {
        const summary=index.comparison[group];
        for (const key of ['interp','future']) {
          const values=index.runs.filter(r=>r.group===group && r.percent===10).map(r=>100*r[key]);
          assert.equal(values.length,3);
          const avg=values.reduce((a,x)=>a+x,0)/3;
          const sd=Math.sqrt(values.reduce((a,x)=>a+(x-avg)**2,0)/2);
          const actual=summary[key+'_pct'];
          assert(Math.abs(actual[0]-avg)<.00001 && Math.abs(actual[1]-sd)<.00001);
        }
      }
    }
    if (weighted.length || comparison) {
      assert.equal(index.runs.length,60);
      assert.equal(index.runs.flatMap(r=>r.steps).length,480);
      assert.equal(index.runs.flatMap(r=>r.steps).reduce((n,s)=>n+s.curve.length,0),29280);
      if (fs.existsSync(previous)) {
        const old = JSON.parse(fs.readFileSync(previous,'utf8').split('window.hw2Index=')[1].trim().slice(0,-1));
        assert.deepEqual(original,old.runs);
        assert.deepEqual(index.comparison,old.comparison);
        assert.deepEqual(index.frontFVM,old.frontFVM);
      }
      assert(comparison);
      assert.equal(Object.keys(comparison).length,9);
      for (const residual of ['strong','box']) for (const w of [.1,.25,.5]) {
        const fits=weighted.filter(r=>r.residual===residual && r.pde_weight===w);
        assert.deepEqual(fits.map(r=>r.seed).sort(),[17,29,43]);
        assert(fits.every(r=>r.group===residual+'_w'+Math.round(100*w) && r.percent===10 &&
          r.labels===5600 && r.activation==='tanh' && r.updates===30000));
      }
      for (const [group,measures] of Object.entries(comparison)) {
        const fits=index.runs.filter(r=>r.group===group && r.percent===10);
        assert.equal(fits.length,3);
        assert.equal(Object.keys(measures).length,group==='conditions'?6:8);
        for (const key of ['interp','future']) {
          const a=fits.map(r=>r[key]*100), mean=a.reduce((s,x)=>s+x,0)/3;
          const sd=Math.sqrt(a.reduce((s,x)=>s+(x-mean)**2,0)/2);
          const [m,s]=measures[key+'_pct'];
          assert(Math.abs(m-mean)<.00001 && Math.abs(s-sd)<.00001);
        }
      }
    }
  }
  for (const run of index.runs) {
    if (!partial) assert.deepEqual(run.steps.map(s=>s.step),index.steps);
    for (const item of run.steps) {
      assert.equal(item.curve.length,item.step===30000?201:41);
      assert(item.curve.every(x=>Number.isFinite(x)&&x>=0));
      const size = fs.statSync(path.join(root,'hw2-data',item.key+'.js')).size;
      assert(size>0 && size<100_000_000);
    }
  }
  // Capture the actual decoded map values passed to the renderer. Recompute
  // the full-grid error, allowing for signed int16 quantization of both maps.
  await page.evaluate(() => {
    const drawMap=Plots.draw;
    window.testMaps={};
    Plots.draw=(canvas,options)=>{
      if (canvas.id.startsWith('study')) window.testMaps[canvas.id]=options.values;
      drawMap(canvas,options);
    };
  });
  const frame = async (k,expected) => {
    const stats = await page.locator('#studyFrame').evaluate((el,i) => {
      el.value=i;
      el.dispatchEvent(new Event('input'));
      const {studyFvm:h,studyPred:p,studyDiff:d}=window.testMaps;
      if (!d.every((v,j)=>v===p[j]-h[j])) throw Error('Incorrect signed map');
      return [gap(h,p,h),gap(p,h,h),Number($('studyScore').textContent.match(/[\d.]+(?=%)/)[0])/100];
    },k);
    assert.equal(stats[0],stats[1]);
    assert(Math.abs(stats[0]-stats[2])<.0005, JSON.stringify(stats));
    if (expected!=null) assert(Math.abs(stats[0]-expected)<.0005,'Wrong selected prediction');
  };
  assert.equal(await page.locator('#studyFrame').getAttribute('max'),'200');
  await frame(0);
  await frame(140);
  assert(!(await page.locator('#studyZone').getAttribute('class')||'').includes('future'));
  await frame(141);
  assert((await page.locator('#studyZone').getAttribute('class')).includes('future'));
  await frame(150);
  await select('Step',500);
  assert.equal(await page.locator('#studyFrame').getAttribute('max'),'40');
  assert.equal(await page.locator('#studyTime').innerText(),'7.50 s');
  await frame(30);
  await select('Seed',43);
  await select('Percent',10);
  await select('Group','hybrid');
  await select('Step',30000);
  assert.equal(await page.locator('#studyFrame').inputValue(),'150');
  await frame(200);
  await select('Group','physics');
  assert.equal(await page.locator('#studyPercent').inputValue(),'0');
  assert.match(await page.locator('#studyPredTitle').innerText(),/^PDE \+ IC \+ BC\s+강형/);
  await select('Group','conditions');
  assert.equal(await page.locator('#studyPercent').inputValue(),'10');
  assert.match(await page.locator('#studyPredTitle').innerText(),/^Data \+ IC \+ BC\s+λ = 0/);
  if (index.runs.some(run=>run.group==='improved')) {
    await select('Group','improved');
    assert.match(await page.locator('#studyMethod').innerText(),/Data \+ PDE \+ IC \+ BC · 강형 · 적응 가중치/);
  }
  if (integral.length && index.comparison) {
    await select('Group','box');
    assert.equal(await page.locator('#studyPercent').inputValue(),'10');
    assert(await page.locator('#studyPercent').isDisabled());
    assert.match(await page.locator('#studyIntegral').innerText(),/가우스 구적/);
    assert.match(await page.locator('#studyPredTitle').innerText(),/^Data \+ PDE \+ IC \+ BC\s+적분형 · λ = 1/);
    for (const run of integral) {
      await select('Seed',run.seed);
      assert.equal(await page.locator('#studyInterp').innerText(),(100*run.interp).toFixed(2)+'%');
      assert.equal(await page.locator('#studyFuture').innerText(),(100*run.future).toFixed(2)+'%');
      for (const step of run.steps) {
        await select('Step',step.step);
        const last=step.curve.length-1;
        await frame(.7*last);
        await frame(last);
      }
    }
    await page.click('#studyComparison summary');
    assert.equal(await page.locator('#studyComparisonRows tr').count(),10);
    assert.match(await page.locator('#studyReference').innerText(),/124\.126 mm.+3\.017 mm/);
    for (const group of ['hybrid','improved','box']) {
      const button=page.locator('[data-pick="'+group+'"]');
      await button.click();
      await loaded();
      assert.equal(await button.getAttribute('aria-pressed'),'true');
      assert.equal(await page.locator('#studyGroup').inputValue(),group);
      assert.equal(await page.locator('#studyPercent').inputValue(),'10');
      assert.equal(await page.locator('#studyStep').inputValue(),'30000');
      assert.equal(await page.locator('#studySeed').inputValue(),'43');
      assert.equal(await page.locator('#studyIntegral').isVisible(),group==='box');
      const values=Object.entries(index.comparison[group]).map(([metric,pair])=>
        pair.map(v=>v.toFixed(metric==='flux_rms'?5:metric.endsWith('_mm')?3:2)).join(' ± '));
      assert.deepEqual(await page.locator('#studyComparisonRows td.current').allTextContents(),values);
    }
  }
  if (comparison) {
    assert.equal(await page.locator('#studyGroup option').count(),6);
    assert.deepEqual(await page.locator('#studyWeight option').evaluateAll(options=>options.map(o=>+o.value)),
      [0,.1,.25,.5,1]);
    await page.click('#studyWeights summary');
    assert.equal(await page.locator('#studyWeightRows tr').count(),5);
    for (const method of ['hybrid','box']) {
      await select('Group',method);
      for (const w of [0,.1,.25,.5,1]) {
        await select('Weight',w);
        const actual=w===0?'conditions':w===1?method:(method==='hybrid'?'strong':'box')+'_w'+Math.round(w*100);
        const fits=index.runs.filter(r=>r.group===actual && r.percent===10);
        assert.equal(fits.length,3);
        assert.equal(await page.locator('#studyIntegral').isVisible(),method==='box' && w>0);
        assert((await page.locator('#studyPredTitle').innerText()).includes('λ = '+w+' ·'));
        const selected=await page.locator('#studyGroup option:checked').textContent();
        if (!w) {
          assert.match(await page.locator('#studyMethod').innerText(),/대조군/);
          assert(!selected.includes('PDE'));
        } else {
          assert(selected.includes('Data + PDE + IC + BC'));
          assert((await page.locator('#studyMethod').innerText()).includes('Data + '+w+' × PDE + IC + BC'));
        }
        for (const run of fits) {
          await select('Seed',run.seed);
          assert.equal(await page.locator('#studyInterp').innerText(),(100*run.interp).toFixed(2)+'%');
          assert.equal(await page.locator('#studyFuture').innerText(),(100*run.future).toFixed(2)+'%');
          for (const check of run.pde_weight!=null ? run.steps : run.steps.slice(-1)) {
            await select('Step',check.step);
            const last=check.curve.length-1;
            await frame(.7*last,check.curve[.7*last]);
            await frame(last,check.curve[last]);
          }
        }
        const button=page.locator('[data-family="'+method+'"][data-weight="'+w+'"]');
        assert.equal(await button.getAttribute('aria-pressed'),'true');
        const [m,s]=comparison[actual].future_pct;
        assert((await button.textContent()).includes(m.toFixed(2)+' ± '+s.toFixed(2)+'%'));
      }
    }
    await page.click('[data-family="hybrid"][data-weight="0.25"]');
    await loaded();
    assert.equal(await page.locator('#studyWeight').inputValue(),'0.25');
    assert.equal(await page.locator('#studyGroup').inputValue(),'hybrid');
    assert.equal(await page.locator('#studySeed').inputValue(),'43');
    await select('Percent',100);
    assert(await page.locator('#studyWeightControl').isHidden());
    assert.equal(await page.locator('#studyWeightRows button[aria-pressed=true]').count(),0);
    await select('Percent',10);
    await select('Group','box');
    assert.equal(await page.locator('#studyWeight').inputValue(),'0.25');
    for (const [metric,key,digits] of [['front','width_mm',3],['volume','volume_max_pct',2],
                                       ['gradients','median_cos',3]]) {
      await select('WeightMetric',metric);
      const [m,s]=comparison.box_w25[key];
      assert((await page.locator('#studyWeightRows button[aria-pressed=true]').textContent())
        .includes(m.toFixed(digits)+' ± '+s.toFixed(digits)));
    }
    assert.equal(await page.locator('#studyWeightRows [data-weight="0"]').count(),0);
    await page.click('[data-pick="box"]');
    await loaded();
    assert.equal(await page.locator('#studyWeight').inputValue(),'1');
    await select('WeightMetric','front');
  }
  await page.click('#lang');
  assert.match(await page.locator('#studyZone').innerText(),/Extrapolation/);
  if (index.comparison) {
    assert.match(await page.locator('#studyIntegral').innerText(),/Gauss rule/);
    assert.match(await page.locator('#studyComparison summary').innerText(),/Data \+ PDE \+ IC \+ BC/);
    assert.match(await page.locator('#studyPredTitle').innerText(),/Integral · λ = 1/);
  }
  await page.click('#studyPlay');
  await page.waitForFunction(()=>+$('studyFrame').value>0 && +$('studyFrame').value<+$('studyFrame').max);
  await page.click('#studyPlay');
  for (const width of [320,375,412,730,768,920,960,1280]) {
    await page.setViewportSize({width,height:980});
    if (width<=730) await page.click('#studyTabs button:last-child');
    const dim = await page.evaluate(() => [
      document.body.scrollWidth,innerWidth,$('studyDiff').clientWidth,
      Array.from(document.querySelectorAll('#studyMaps canvas')).filter(x=>x.clientWidth).length
    ]);
    assert(dim[0]<=dim[1] && dim[2]>0 && dim[3]===(width<=730?1:3),JSON.stringify(dim));
    if (index.comparison) assert(await page.locator('#studyComparison .tablewrap')
      .evaluate(el=>el.scrollWidth<=el.clientWidth+1),'10% comparison overflow at '+width);
    if (comparison) assert(await page.locator('#studyWeights .tablewrap')
      .evaluate(el=>el.scrollWidth<=el.clientWidth+1),'PDE weight comparison overflow at '+width);
  }
  await page.click('#assignments a:first-child');
  await page.waitForSelector('#lab:visible');
  assert.match(await page.locator('#readout').innerText(), /100\.00%/);
  await page.goto(new URL('hw2.html',url).href);
  await loaded();
  if (index.comparison) {
    await page.goto(new URL('integral.html',url).href);
    await loaded();
    assert.equal(await page.locator('#studyGroup').inputValue(),'box');
    assert.equal(await page.locator('#studyPercent').inputValue(),'10');
    assert.equal(await page.locator('#studyStep').inputValue(),'30000');
  }
  if (comparison) {
    await page.goto(new URL('weights.html',url).href);
    await loaded();
    assert.equal(await page.locator('#studyGroup').inputValue(),'hybrid');
    assert.equal(await page.locator('#studyPercent').inputValue(),'10');
    assert.equal(await page.locator('#studyWeight').inputValue(),'1');
    assert(await page.locator('#studyWeightRows').isVisible());
    await page.goto(new URL('index.html?method=box&weight=0.1#hw2',url).href);
    await loaded();
    assert.equal(await page.locator('#studyGroup').inputValue(),'box');
    assert.equal(await page.locator('#studyWeight').inputValue(),'0.1');
    assert.equal(await page.locator('#studySeed').inputValue(),'17');
    assert.match(requests.at(-1),/box_w10_10_17_30000\.js/);
  }
  assert.deepEqual(errors,[]);
  console.log(new URL(url).protocol,index.runs.length,'runs,',index.missing,'pending. Viewer checks passed.');
}

(async () => {
  if (!partial) checkOriginalMovies();
  const browser=await chromium.launch({executablePath,headless:true});
  const server=http.createServer(serve);
  try {
    const urls=[pathToFileURL(path.join(root,'index.html')).href];
    if (!fileOnly) {
      await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
      urls.push('http://127.0.0.1:'+server.address().port+'/');
    }
    for (const url of urls) {
      const page=await browser.newPage({viewport:{width:1366,height:990}});
      await check(page,url);
      await page.close();
    }
  } finally {
    await browser.close();
    if (server.listening) server.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1;});
