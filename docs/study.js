// AI assistance: OpenAI Codex. All HW2 movies are read locally, on demand.
(() => {
  'use strict';
  const text = {
    title: ['박막 두께 예측과 수치해 비교', 'Film thickness predictions vs FVM'],
    moviesTitle: ['대표 비교 영상', 'Comparison videos'],
    moviesGuide: ['0초부터 10초까지 모델별 예측을 수치해와 나란히 비교합니다.', 'Compare predictions with FVM from 0 to 10 s.'],
    moviesDuration: ['2편 · 각 20초', '2 clips · 20 s each'],
    moviesModels: ['모델별 예측', 'Model predictions'],
    moviesResiduals: ['PDE 형식과 가중치', 'PDE form and weight'],
    moviesOpen: ['새 탭에서 열기 ↗', 'Open in new tab ↗'],
    moviesSave: ['MP4 저장', 'Download MP4'],
    moviesStart: ['0초 · 시작', '0 s · Start'],
    moviesBoundary: ['7초 · 학습 구간 끝', '7 s · Training cutoff'],
    moviesEnd: ['10초 · 외삽', '10 s · Forecast'],
    moviesJump: ['물리 시각으로 이동', 'Jump to a physical time'],
    moviesMeta: ['시드 17 · 30,000 스텝 · 201장 · 0.5배속', 'Seed 17 · 30,000 steps · 201 frames · 0.5× speed'],
    moviesCases: [
      'Data와 Data + PDE + IC + BC는 관측 데이터의 10%로 학습했고, PDE + IC + BC에는 내부 관측값을 제공하지 않았습니다. 두 PDE 모델은 강형 잔차에 가중치 λ = 1을 적용했습니다.',
      'Compare FVM with three models. Data and Data + PDE + IC + BC use 10% of the observations. PDE + IC + BC uses no interior observations. Both PDE models use the strong form with λ = 1.'
    ],
    moviesVariants: [
      'Data + PDE + IC + BC에 관측 데이터의 10%를 사용했습니다. 강형 λ = 0.1, 강형 λ = 1, 적분형 λ = 1에서 액막 전선의 폭과 오차를 비교해 보세요.',
      'Compare FVM with three Data + PDE + IC + BC runs using 10% observations. Look at the front and errors for strong λ = 0.1, strong λ = 1 and integral λ = 1.'
    ],
    moviesHelp: [
      '영상은 아래 선택과 독립적입니다. 각 모델에 (x, y, t)를 넣어 0.05초마다 직접 예측했습니다. 이전 예측을 다음 입력으로 사용하지 않습니다. 7초 이후는 외삽입니다.',
      'The clips are independent of the controls below. Each model predicts directly at (x, y, t) every 0.05 s, without feeding previous predictions into the next step. Times after 7 s are extrapolations.'
    ],
    moviesError: ['영상 재생이 안 되면 MP4를 저장해 열어 보세요.', 'If playback fails, download the MP4 and open it locally.'],
    method: ['학습에 사용한 손실 항', 'Loss terms used in training'], data: ['관측 데이터 비율 · 점 수', 'Observations · points'],
    weight: ['PDE 가중치 λ', 'PDE weight λ'],
    terms: [
      'Data는 관측값, PDE는 지배방정식, IC는 초기조건, BC는 경계조건입니다. λ는 PDE 손실에 곱하는 가중치입니다.',
      'Data means observations, PDE the governing equation, IC the initial condition, and BC the boundary conditions. λ multiplies the PDE loss.'
    ],
    weightTitle: ['10% 데이터 · Data + λ × PDE + IC + BC', '10% observations · Data + λ × PDE + IC + BC'],
    weightHelp: [
      '강형은 점마다 지배방정식을, 적분형은 작은 시공간 상자마다 질량 보존을 확인합니다. λ = 0은 공통 대조군인 Data + IC + BC입니다. 시드 17·29·43의 평균 ± 표본 표준편차를 표시합니다. 각 칸을 누르면 선택한 시드의 30,000 스텝 예측을 봅니다.',
      'Strong form checks the equation at points. Integral form checks mass balance in small space-time boxes. Both share the Data + IC + BC control at λ = 0. Values are means ± sample standard deviations over seeds 17, 29 and 43. Select a cell to view the prediction at 30,000 steps for the current seed.'
    ],
    noPDE: ['두 방식 공통 대조군 · PDE 잔차 제외', 'Shared control · PDE residual omitted'],
    errors: ['보간과 외삽','Interpolation and extrapolation'],
    front: ['내부 두께와 전선 폭','Interior thickness and front width'],
    volume: ['외부 오탐과 체적','False wet areas and volume'],
    gradients: ['기울기 충돌과 크기','Gradient conflict and magnitude'],
    errorsNote: ['보간은 0.05–7초의 미관측 좌표, 외삽은 7.05–10초의 전체 격자에서 계산한 상대 L₂입니다.',
      'Relative L₂ on held-out points at 0.05–7 s and the full grid at 7.05–10 s.'],
    frontNote: ['두께 편향은 보간점 중 3×3 이웃 전체의 FVM 두께가 0.08 mm 이상인 곳에서 예측 − FVM의 평균입니다. 음수는 과소 예측입니다. 전선 폭은 7초 중앙 단면에서 정점 하류의 80–20% 구간입니다. FVM 기준값은 3.017 mm입니다.',
      'Thickness bias is the mean prediction minus FVM at interpolation points with all 3×3 neighbors at least 0.08 mm thick in FVM. Negative values indicate underprediction. Width spans 80–20% of the downstream centerline peak at 7 s. The FVM width is 3.017 mm.'],
    volumeNote: ['외부 오탐률은 외삽 시 3×3 이웃 전체가 FVM 0.08 mm 미만인 곳 중 예측이 0.08 mm 이상인 비율입니다. 최대 체적 오차는 0–10초의 체적을 FVM 초기 체적과 비교합니다.',
      'False wet rate is the fraction of future predictions ≥ 0.08 mm where all 3×3 FVM neighbors are below this threshold. Peak volume error compares volume over 0–10 s to the initial FVM volume.'],
    gradientsNote: ['15,500–30,000 스텝의 고정 평가점에서 500 스텝마다 측정한 값의 시드별 중앙값을 비교합니다. 코사인은 관측값과 PDE 손실의 기울기 방향이 반대일수록 −1에 가까워집니다. 크기 비는 λ‖∇L_PDE‖ / ‖∇L_data‖입니다. λ = 0에서는 PDE 항을 사용하지 않습니다.',
      'Per-seed medians over 30 measurements on fixed probes every 500 steps from 15,500 to 30,000. Cosine approaches −1 for opposite data and PDE gradients. Norm ratio is λ‖∇L_PDE‖ / ‖∇L_data‖. The λ = 0 control omits the PDE term.'],
    interpLabel: ['보간','Interpolation'], futureLabel: ['외삽','Extrapolation'],
    biasLabel: ['내부 편향','Interior bias'], widthLabel: ['전선 폭','Front width'],
    falseLabel: ['외부 오탐률','False wet rate'], volumeLabel: ['최대 체적 오차','Peak volume error'],
    cosLabel: ['코사인','Cosine'], ratioLabel: ['크기 비','Norm ratio'],
    seed: ['시드', 'Seed'], step: ['학습 스텝', 'Training step'],
    ref: ['기준 수치해 · FVM', 'Reference · FVM'], pred: ['예측', 'Prediction'],
    error: ['오차', 'Error'], diff: ['두께 오차 · 예측 − FVM', 'Thickness error · Prediction − FVM'],
    window: ['학습 구간 0–7 s', 'Training window 0–7 s'], future: ['외삽 구간 7 s 초과', 'Extrapolation after 7 s'],
    scores: ['30,000 스텝의 구간별 상대 L₂', 'Pooled relative L₂ at step 30,000'],
    held: ['보간 · 시각당 미관측 1,000점', 'Interpolation · 1,000 held-out points per time'],
    all: ['외삽 · 모든 격자점', 'Extrapolation · all grid cells'],
    mlp: ['MLP 표면 근사', 'MLP surface fitting'],
    strong: ['강형', 'Strong'],
    box: ['적분형', 'Integral'],
    improved: ['강형 · 적응 가중치', 'Strong · Adaptive'],
    adaptive: ['강형 · 적응', 'Strong · Auto'],
    fixedStrong: ['강형 · λ = 1', 'Strong · λ = 1'],
    fixedIntegral: ['적분형 · λ = 1', 'Integral · λ = 1'],
    integral: [
      '매 갱신에서 4×4셀, 0.25초 크기의 시공간 상자 21개를 뽑아 체적 변화량과 순유출량의 합을 계산합니다. 각 면의 2×2 가우스 구적에는 두께와 공간 1차 미분만 필요합니다.',
      'Each update balances the change in film volume against net outflow in 21 space-time boxes spanning 4×4 cells and 0.25 s each. The 2×2 Gauss rule on each face needs only thickness and first spatial derivatives.'
    ],
    compareTitle: ['10% 데이터 · Data + PDE + IC + BC의 고정·적응 가중치 비교', '10% observations · Fixed and adaptive weights for Data + PDE + IC + BC'],
    compareHelp: [
      '고정 가중치 실험에서는 네 항의 가중치가 모두 1입니다. 적응 가중치 실험에서는 강형 잔차를 사용하고 100스텝마다 네 항의 가중치를 조절합니다. 시드 17·29·43의 30,000스텝 평균 ± 표본 표준편차입니다. 열 이름을 누르면 현재 시드의 최종 예측을 봅니다.',
      'Fixed weights are 1 for all four terms. The adaptive run uses a strong residual and adjusts all four weights every 100 steps. Values are means ± sample standard deviations over seeds 17, 29 and 43 at 30,000 steps. Select a column name to show the final prediction for the selected seed.'
    ],
    comparePhysics: [
      '7초 중앙 단면에서 정점 하류 쪽의 반높이 위치를 전선 중심으로, 높이가 80%에서 20%로 낮아지는 거리를 전선 폭으로 측정했습니다. 외삽 RMSE는 7.05–10초 FVM 두께가 0.08 mm 이상인 젖은 영역과 그 미만인 마른 영역에서 계산했습니다.',
      'At 7 s the front center is the downstream half-height crossing of the centerline peak. Width spans 80% to 20% of the peak. Future RMSE uses wet (FVM ≥ 0.08 mm) and dry (FVM < 0.08 mm) regions over 7.05–10 s.'
    ],
    compareMass: [
      '최대 체적 오차는 0–10초의 체적을 FVM 초기 체적과 비교한 값입니다. 국소 보존 잔차는 0.5–6.5초 사이 1초 간격으로 표본을 뽑아 4×4셀, 0.25초 상자에서 면당 12×12 구적점으로 따로 계산했습니다. 영역별 면적을 반영한 무차원 RMS입니다.',
      'Peak volume error compares the volume during 0–10 s to the initial FVM volume. The dimensionless area-weighted RMS of the local balance uses independent samples at 1 s intervals from 0.5 to 6.5 s and 12×12 quadrature nodes per face on 4×4-cell, 0.25 s boxes.'
    ],
    compareCost: [
      '세 학습이 동시에 진행되는 동안 같은 모델을 고정해 한 스레드로 측정한 Adam 갱신 시간의 시드별 중앙값을 집계했습니다. 검증·저장 시간은 제외하며 Adaptive는 일반 갱신 99회와 가중치 갱신 1회를 반영한 추정치입니다.',
      'CPU time summarizes per-seed medians for one-thread Adam updates at the same fixed weights while three training jobs ran concurrently. Validation and saving are excluded. Adaptive estimates one weight update per 99 regular updates.'
    ],
    measure: ['평가 항목', 'Metric'],
    interp_pct: ['보간 상대 L₂ (%)', 'Interpolation relative L₂ (%)'],
    future_pct: ['외삽 상대 L₂ (%)', 'Extrapolation relative L₂ (%)'],
    x50_mm: ['7초 전선 중심 (mm)', 'Front center at 7 s (mm)'],
    abs_x50_mm: ['7초 전선 중심 절대오차 (mm)', 'Absolute front-center error at 7 s (mm)'],
    width_mm: ['7초 전선 폭 (mm)', 'Front width at 7 s (mm)'],
    wet_rmse_mm: ['젖은 영역 외삽 RMSE (mm)', 'Wet-region future RMSE (mm)'],
    dry_rmse_mm: ['마른 영역 외삽 RMSE (mm)', 'Dry-region future RMSE (mm)'],
    volume_max_pct: ['최대 체적 오차 (%)', 'Peak volume error (%)'],
    flux_rms: ['국소 보존 잔차 RMS', 'Local mass-balance RMS'],
    cpu_ms: ['CPU 갱신 시간 (ms)', 'CPU time per update (ms)'],
    pending: ['예측 데이터 불러오는 중', 'Loading prediction data'],
    loadError: ['데이터를 열 수 없습니다. HW2 내보내기와 브라우저의 gzip 지원을 확인하세요.',
      'Check the local HW2 export and browser gzip support.'],
    point: ['지도 위에서 각 셀의 기준 두께, 예측값과 오차를 확인할 수 있습니다.',
      'Point to a cell to compare its FVM thickness, prediction and signed error.'],
    notes: [
      '시각별 상대 L₂는 전체 격자에서 ‖예측 − FVM‖₂ / ‖FVM‖₂로 계산합니다. 구간별 값은 0.05초 간격의 평가점을 모아 계산하며 초기 시각은 제외합니다. 최종 예측은 0.05초, 중간 예측은 0.25초 간격입니다. 두께 색은 0–4 mm로 고정하며 오차 지도는 매 시각의 최대 절댓값에 맞춥니다. 음수도 오차 계산에 포함합니다.',
      'Time slices use ‖prediction − FVM‖₂ / ‖FVM‖₂ over the full grid. Pooled scores combine the evaluation points at 0.05 s intervals, excluding the initial state. Final predictions use 0.05 s intervals and intermediate ones use 0.25 s. Thickness colors span 0–4 mm. Error colors follow the maximum absolute discrepancy in each frame. Negative values count toward the errors.'
    ]
  };
  const losses = {mlp:'Data', hybrid:'Data + PDE + IC + BC', physics:'PDE + IC + BC',
    conditions:'Data + IC + BC', improved:'Data + PDE + IC + BC', box:'Data + PDE + IC + BC'};
  const form = {mlp:'mlp', hybrid:'strong', physics:'strong', improved:'improved', box:'box'};
  const word = key => L(...text[key]);
  const methodName = key => losses[key] + (form[key] ? ' · '+word(form[key]) : '');
  const put = (id, s) => { $(id).textContent = s; };
  const fmtInt = n => n.toLocaleString('en-US');
  const maps = ['studyFvm','studyPred','studyDiff'];
  const group = $('studyGroup'), percent = $('studyPercent'), seed = $('studySeed'), step = $('studyStep');
  const weight = $('studyWeight'), params = new URLSearchParams(location.search), direct = params.get('method');
  const compareButtons = Array.from($('studyComparison').querySelectorAll('[data-pick]'));
  const timeline = $('studyFrame'), chart = $('studyCurve');
  const movies = new Map(), pending = new Map();
  let ticket = 0, clock = 0, catalog, run, checkpoint, ref, pred;
  let state = 'pending', active = 0, lastPercent = direct==='box' || params.has('weight') ? 10 : 100, desiredStep = 30000;
  let desiredWeight = Number(params.get('weight') ?? 1);
  $('studyWeights').open = params.has('weight');
  const studying = () => !$('study').hidden;
  const gallery = $('studyMovies'), player = $('studyMovie');
  const clipButtons = Array.from($('studyMovieChoices').querySelectorAll('[data-movie]'));
  const requestedClip = clipButtons.find(b=>b.dataset.movie===params.get('video'));
  let clip = requestedClip?.dataset.movie ?? 'models';

  function clipLabels() {
    $('studyMovieChoices').setAttribute('aria-label',word('moviesTitle'));
    $('studyMovieJumps').setAttribute('aria-label',word('moviesJump'));
    for (const btn of clipButtons) {
      const selected = btn.dataset.movie===clip;
      btn.setAttribute('aria-pressed',String(selected));
      if (selected) player.setAttribute('aria-label',word(btn.dataset.s));
    }
    put('studyMovieCaption',word(clip==='models'?'moviesCases':'moviesVariants'));
  }
  function showClip(key) {
    if (!studying() || !gallery.open || player.dataset.movie===key) return;
    player.pause();
    clip=key;
    const base='./media/hw2-'+key;
    $('studyMovieError').hidden=true;
    player.dataset.movie=key;
    player.poster=base+'.jpg';
    player.preload='metadata';
    $('studyMovieOpen').href=$('studyMovieSave').href=player.src=base+'.mp4';
    clipLabels();
  }
  gallery.addEventListener('toggle',()=>{
    if (gallery.open) showClip(clip);
    else player.pause();
  });
  for (const btn of clipButtons) btn.onclick=()=>showClip(btn.dataset.movie);
  for (const btn of $('studyMovieJumps').querySelectorAll('[data-time]')) btn.onclick=()=>{
    player.pause();
    // The same 201 frames are sampled at 20 Hz in physical time and encoded at 10 fps.
    player.currentTime=2*Number(btn.dataset.time);
  };
  player.addEventListener('error',()=>{ $('studyMovieError').hidden=false; });
  player.addEventListener('play',()=>{
    if (!gallery.open || !studying()) player.pause();
    else stop();
  });
  window.addEventListener('pagehide',()=>player.pause());
  if (requestedClip) gallery.open=true;

  // Script loading also works for a double-clicked file:// viewer.
  function script(name) {
    return new Promise((resolve, reject) => {
      const el = document.createElement('script');
      el.src = './hw2-data/' + name + '.js';
      el.onload = () => { el.remove(); resolve(); };
      el.onerror = () => { el.remove(); reject(new Error(name)); };
      document.head.append(el);
    });
  }
  window.hw2Movie = (name, frames, scale, data) => pending.set(name, {frames, scale, data});
  async function decode(name) {
    await script(name);
    const {frames, scale, data} = pending.get(name);
    pending.delete(name);
    const compressed = Uint8Array.from(atob(data), c => c.charCodeAt(0));
    const stream = new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'));
    const bytes = new Uint8Array(await new Response(stream).arrayBuffer());
    const size = 96 * 96, count = frames * size;
    if (bytes.length !== 2 * count || !(scale > 0)) throw Error('Invalid HW2 movie');
    const q = new Int16Array(count);
    for (let i=0; i<count; i++) {
      const code = bytes[i] | (bytes[i+count] << 8);
      q[i] = (code >>> 1) ^ -(code & 1);
    }
    for (let i=size; i<count; i++) q[i] += q[i-size];
    for (let i=96; i<count; i++) if (i%size >= 96) q[i] += q[i-96];
    for (let i=1; i<count; i++) if (i%96) q[i] += q[i-1];
    const h = Float64Array.from(q, z => z * scale);
    return Array.from({length:frames}, (_,i) => h.subarray(i*size, (i+1)*size));
  }
  function movie(name) {
    if (!movies.has(name)) {
      const load = decode(name).then(v => {
        for (const [key, value] of movies) {
          if (movies.size <= 4) break;
          if (key !== 'fvm' && key !== checkpoint.key && value.done) movies.delete(key);
        }
        load.done = true;
        return v;
      }).catch(e => { movies.delete(name); throw e; });
      movies.set(name, load);
    }
    return movies.get(name);
  }
  function options(el, choices, selected, format=String) {
    const items = Array.from(new Set(choices));
    el.replaceChildren(...items.map(key => new Option(format(key), key)));
    if (items.includes(selected)) el.value = selected;
    el.disabled = items.length === 1;
  }
  function sweep(method) {
    const kind = method==='hybrid' ? 'strong' : 'box';
    return window.hw2Index.runs.filter(r=>r.percent===10 && (
      r.group==='conditions' || r.group===method || (r.pde_weight!=null && r.residual===kind)));
  }
  const lambda = r => r.group==='conditions' ? 0 : (r.pde_weight ?? 1);
  const measures = {
    errors: [['interp_pct','interpLabel',2,'%'],['future_pct','futureLabel',2,'%']],
    front: [['interp_wet_interior_bias_mm','biasLabel',3,' mm'],['width_mm','widthLabel',3,' mm']],
    volume: [['future_dry_exterior_false_wet_pct','falseLabel',2,'%'],['volume_max_pct','volumeLabel',2,'%']],
    gradients: [['median_cos','cosLabel',3,''],['weighted_ratio','ratioLabel',3,'']]
  };
  function choose() {
    const runs = window.hw2Index.runs;
    options(group, runs.filter(r => r.pde_weight==null).map(r => r.group), group.value || direct || 'mlp', methodName);
    const method = runs.filter(r => r.group === group.value);
    options(percent, method.map(r => r.percent).sort((a,b)=>b-a), lastPercent, p =>
      p+'% · '+fmtInt(method.find(r => r.percent === p).labels));
    let selected = method.filter(r => r.percent === +percent.value);
    const varying = +percent.value===10 && ['hybrid','box'].includes(group.value);
    $('studyWeightControl').hidden = !varying;
    if (varying) {
      const series = sweep(group.value);
      const choices = series.map(lambda).sort((a,b)=>a-b);
      options(weight, choices, choices.includes(desiredWeight) ? desiredWeight : 1, w=>
        w===0 ? L('0 · PDE 제외','0 · No PDE') : String(w));
      if (+weight.value===0) group.selectedOptions[0].text=losses.conditions+' · '+word(form[group.value])+' (λ = 0)';
      selected = series.filter(r=>lambda(r)===+weight.value);
    }
    options(seed, selected.map(r => r.seed), +seed.value || 17);
    run = selected.find(r => r.seed === +seed.value);
    options(step, run.steps.map(s => s.step).reverse(), desiredStep, fmtInt);
    checkpoint = run.steps.find(s => s.step === +step.value);
  }
  function compareWeights() {
    const panel = $('studyWeights');
    const table=window.hw2Index.weightComparison;
    panel.hidden = !table;
    if (panel.hidden) return;
    const metric=$('studyWeightMetric').value;
    put('studyWeightNotes',word(metric+'Note'));
    const series = ['hybrid','box'].map(sweep);
    const rows = [...new Set(series.flat().map(lambda))].sort((a,b)=>a-b).map(w=>{
      const tr=document.createElement('tr'), heading=document.createElement('th');
      heading.scope='row';
      heading.textContent=String(w);
      tr.append(heading);
      for (const [i,family] of series.entries()) {
        const fit=family.find(r=>lambda(r)===w);
        const td=document.createElement('td');
        tr.append(td);
        if (w===0 && metric==='gradients') { td.textContent='—'; continue; }
        const button=document.createElement('button');
        button.type='button';
        button.dataset.family=i===0 ? 'hybrid':'box';
        button.dataset.weight=w;
        const current=run.group===fit.group && checkpoint.step===30000 && run.percent===10;
        button.setAttribute('aria-pressed', String(current));
        for (const [key,title,digits,unit] of measures[metric]) {
          const [mean,sd]=table[fit.group][key];
          const line=document.createElement('span');
          const label=document.createElement('span');
          label.textContent=word(title);
          line.append(label, ' '+mean.toFixed(digits)+' ± '+sd.toFixed(digits)+unit);
          button.append(line);
        }
        button.setAttribute('aria-label',methodName(w===0?'conditions':button.dataset.family)+' · λ = '+w+' · '+
          Array.from(button.children,span=>span.textContent).join(' · '));
        td.append(button);
      }
      return tr;
    });
    $('studyWeightRows').replaceChildren(...rows);
  }
  function compareMethods() {
    const table = window.hw2Index?.comparison;
    $('studyComparison').hidden = !table;
    if (!table) return;
    const front=window.hw2Index.frontFVM;
    put('studyReference',L('7초 FVM 기준 · 전선 중심 ','FVM at 7 s · Front center ')+
      front.x50_mm.toFixed(3)+' mm · '+L('전선 폭 ','Width ')+front.width_mm.toFixed(3)+' mm');
    const current = run.percent===10 && checkpoint.step===30000 ? run.group : null;
    for (const button of compareButtons) button.setAttribute('aria-pressed',String(button.dataset.pick===current));
    const rows = Object.keys(table.box).map(key => {
      const tr=document.createElement('tr'), heading=document.createElement('th');
      heading.scope='row';
      heading.textContent=word(key);
      tr.append(heading);
      for (const button of compareButtons) {
        const method=button.dataset.pick, td=document.createElement('td');
        const digits=key==='flux_rms' ? 5 : key.endsWith('_mm') ? 3 : 2;
        const [mean,sd]=table[method][key].map(v=>v.toFixed(digits));
        const spread=document.createElement('span');
        spread.textContent='± '+sd;
        td.append(mean+' ',spread);
        td.classList.toggle('current',method===current);
        tr.append(td);
      }
      return tr;
    });
    $('studyComparisonRows').replaceChildren(...rows);
  }
  function labels() {
    document.querySelectorAll('[data-s]').forEach(el => { el.textContent = word(el.dataset.s); });
    clipLabels();
    const missing = window.hw2Index?.missing;
    const ready = missing ? L('일부 스텝 준비 중','Some checkpoints pending') :
      L('저장된 실험 결과','Saved predictions');
    put('studyStatus', state === 'ready' ? ready : word(state));
    put('studyPlay', clock ? L('Ⅱ 정지','Ⅱ Pause') : L('▶ 재생','▶ Play'));
    timeline.setAttribute('aria-label', L('물리 시간','Physical time'));
    chart.setAttribute('aria-label', L('시간별 상대 L₂ 오차','Relative L₂ error over time'));
    if (!run) return;
    const family = run.pde_weight==null ? run.group : group.value;
    const fixed = !['mlp','improved'].includes(family);
    const variant = [form[family] && word(form[family]),fixed && 'λ = '+lambda(run)].filter(Boolean).join(' · ');
    put('studyPredTitle',losses[family]);
    const detail = document.createElement('small');
    detail.textContent=variant+' · '+fmtInt(checkpoint.step)+' '+L('스텝','steps');
    $('studyPredTitle').append(' ',detail);
    const objective=fixed ? losses[family].replace('PDE',lambda(run)+' × PDE') : losses[family];
    put('studyMethod','Tanh · '+objective+' · '+(family==='conditions'?word('noPDE'):word(form[family])));
    $('studyIntegral').hidden = family!=='box';
    put('studyIntegral', word('integral'));
    compareMethods();
    compareWeights();
    put('studyRate', (checkpoint.curve.length === 201 ? '0.05' : '0.25')+' s · '+
        L('격자 전체 상대 L₂','Full-grid relative L₂'));
    $('studyScores').hidden = run.interp == null;
    if (run.interp != null) {
      put('studyInterp', pct(run.interp));
      put('studyFuture', pct(run.future));
    }
    put('studyNotes', word('notes'));
    maps.forEach(id => $(id).setAttribute('aria-label', $(id).previousElementSibling.textContent));
  }
  function renderCurve(k) {
    const values = checkpoint.curve, w = chart.clientWidth, h = chart.clientHeight;
    if (!w) return;
    const dpr = Math.min(3, devicePixelRatio || 1);
    const width = Math.round(w*dpr), height = Math.round(h*dpr);
    if (width !== chart.width || height !== chart.height) { chart.width = width; chart.height = height; }
    const c = chart.getContext('2d');
    c.setTransform(width/w, 0, 0, height/h, 0, 0);
    c.clearRect(0,0,w,h);
    const a = 48, b = w-16, top = 11, bottom = h-23;
    const ceiling = Math.max(10,Math.ceil(Math.max(...values)*100/10)*10);
    const x = t => a+(b-a)*t, y = v => bottom-(bottom-top)*100*v/ceiling;
    const line = (x1,y1,x2,y2,col) => {
      c.beginPath(); c.moveTo(x1,y1); c.lineTo(x2,y2); c.strokeStyle=col; c.lineWidth=1; c.stroke();
    };
    c.fillStyle='#eaf7f3'; c.fillRect(a,top,x(.7)-a,bottom-top);
    c.fillStyle='#fff4e7'; c.fillRect(x(.7),top,b-x(.7),bottom-top);
    c.font='11px "Segoe UI",sans-serif'; c.textAlign='right'; c.fillStyle='#506575';
    for (let j=0;j<=4;j++) {
      const yy = bottom-(bottom-top)*j/4;
      line(a,yy,b,yy,'#cfdedb'); c.fillText(ceiling*j/4+'%',a-7,yy+4);
    }
    c.textAlign='center';
    for (let j=0;j<=10;j++) {
      if (w<420 && ![0,2,4,7,10].includes(j)) continue;
      c.fillText(j+' s', x(j/10), bottom+17);
    }
    line(x(.7),top,x(.7),bottom,'#c99355');
    c.beginPath();
    values.forEach((v,i) => c.lineTo(x(i/(values.length-1)),y(v)));
    c.strokeStyle='#096b60'; c.lineWidth=2.3; c.lineJoin='round'; c.stroke();
    const xx=x(k/(values.length-1)), yy=y(values[k]);
    line(xx,top,xx,bottom,'#132f4a');
    c.beginPath(); c.arc(xx,yy,4.5,0,Math.PI*2); c.fillStyle='#132f4a'; c.fill();
    c.strokeStyle='#fff'; c.lineWidth=1.5; c.stroke();
  }
  function render() {
    if (!studying() || state !== 'ready') return;
    const k=+timeline.value, a=ref[k], b=pred[k], values=checkpoint.curve;
    const diff=Float64Array.from(b, (v,i) => v-a[i]);
    const seconds = 10*k/(values.length-1);
    const title = seconds.toFixed(2)+' s';
    put('studyTime',title);
    timeline.setAttribute('aria-valuetext',title);
    put('studyZone', !k ? L('초기 시각','Initial') : seconds<=7 ? L('학습 구간','Training window') : L('외삽','Extrapolation'));
    $('studyZone').classList.toggle('future',seconds>7);
    put('studyScore', L('상대 L₂ ','Relative L₂ ')+pct(values[k]));
    maps.forEach((id,i) => {
      const canvas=$(id);
      canvas.parentElement.classList.toggle('active', i===active);
      if (!canvas.clientWidth) return;
      Plots.draw(canvas,{values:[a,b,diff][i],n:96,lang,mode:i===2?'error':'field',vmax:i===2?0:1});
    });
    put('studyPoint', word('point'));
    renderCurve(k);
  }
  async function load() {
    const id=++ticket;
    stop();
    state='pending'; $('studyResults').hidden=true; labels();
    try {
      catalog ??= script('index');
      await catalog;
      if (id !== ticket) return;
      choose(); labels(); $('studyControls').hidden=false;
      const pair=await Promise.all([movie('fvm'),movie(checkpoint.key)]);
      if (id !== ticket) return;
      const fraction=+timeline.value / +timeline.max;
      pred=pair[1];
      if (pred.length!==checkpoint.curve.length || pair[0].length!==201) throw Error('Wrong HW2 frame count');
      ref=pred.length===201 ? pair[0] : pair[0].filter((_,k)=>k%5===0);
      timeline.max=pred.length-1;
      timeline.value=Math.round(fraction * +timeline.max);
      state='ready'; $('studyResults').hidden=false;
      labels(); render();
    } catch(e) {
      if (id !== ticket) return;
      if (!window.hw2Index) catalog=null;
      state='loadError'; labels(); console.error(e);
    }
  }
  function stop() {
    clearInterval(clock); clock=0;
    put('studyPlay', L('▶ 재생','▶ Play'));
  }
  function route() {
    const on = location.hash === '#hw2';
    if (on === studying()) return;
    document.body.classList.toggle('studying',on);
    $('study').hidden=!on;
    for (const id of ['lab','checks','model']) $(id).hidden=on;
    document.querySelectorAll('#assignments a').forEach((a,i) => {
      if (i===Number(on)) a.setAttribute('aria-current','page');
      else a.removeAttribute('aria-current');
    });
    document.querySelector('footer a:last-child').href=on?'#hw2':'#lab';
    window.scrollTo({top:0,behavior:'instant'});
    if (on) { pause(); load(); showClip(clip); } else { ++ticket; stop(); player.pause(); draw(); }
  }
  for (const el of [group,percent,seed,step,weight]) el.onchange=()=>{
    if (el===percent) lastPercent=+percent.value;
    if (el===group && group.value==='hybrid' && !$('studyWeightControl').hidden) lastPercent=10;
    if (el===step) desiredStep=+step.value;
    if (el===weight) desiredWeight=+weight.value;
    load();
  };
  function showFinal(method, w) {
    lastPercent=10;
    desiredWeight=w;
    group.value=method;
    desiredStep=30000;
    load().then(()=>{
      $('studyControls').scrollIntoView({block:'start'});
      group.focus({preventScroll:true});
    });
  }
  for (const button of compareButtons) button.onclick=()=>showFinal(button.dataset.pick,1);
  $('studyWeightMetric').onchange=compareWeights;
  $('studyWeightRows').onclick=e=>{
    const button=e.target.closest('button');
    if (button) showFinal(button.dataset.family,+button.dataset.weight);
  };
  $('studyPlay').onclick=()=>{
    if (clock) return stop();
    player.pause();
    if (timeline.value===timeline.max) timeline.value=0;
    render();
    clock=setInterval(()=>{
      timeline.value=+timeline.value+1;
      render(); if (timeline.value===timeline.max) stop();
    },10000 / +timeline.max);
    labels();
  };
  timeline.oninput=()=>{ stop(); render(); };
  chart.onclick=e=>{
    stop();
    timeline.value=Math.round(+timeline.max*(e.clientX-chart.getBoundingClientRect().left-48)/(chart.clientWidth-64));
    render();
  };
  const tabs=Array.from($('studyTabs').children);
  tabs.forEach((button,i)=>button.onclick=()=>{
    active=i; tabs.forEach(b=>b.setAttribute('aria-pressed',String(b===button))); render();
  });
  for (const id of maps) {
    const canvas=$(id);
    canvas.onpointermove=e=>{
      const box=canvas.getBoundingClientRect();
      const p=Plots.valueAt(canvas,e.clientX-box.left,e.clientY-box.top);
      if (!p) return put('studyPoint',word('point'));
      const i=Math.min(95,Math.floor(p.x*96)),j=Math.min(95,Math.floor(p.y*96));
      const k=+timeline.value, cell=j*96+i, a=4*ref[k][cell], b=4*pred[k][cell];
      const cm=q=>((q+.5)*20/96).toFixed(2);
      put('studyPoint','('+cm(i)+', '+cm(j)+') cm　FVM '+a.toFixed(4)+' mm　'+word('pred')+
          ' '+b.toFixed(4)+' mm　Δ '+(b-a).toFixed(4)+' mm');
    };
    canvas.onpointerleave=()=>put('studyPoint',word('point'));
  }
  $('lang').addEventListener('click',()=>{
    if (!studying()) return;
    if (run) choose();
    labels(); render();
  });
  document.querySelector('footer a:last-child').addEventListener('click',()=>{
    if (studying()) window.scrollTo({top:0});
  });
  window.addEventListener('hashchange',route);
  window.addEventListener('resize',render);
  route();
})();
