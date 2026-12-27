'use strict';
// AI use: OpenAI Codex assisted with bilingual explanations and interface text.
const words={
tracking:['원형 액막의 전선 · 0.08 mm','Cap front at 0.08 mm'],
tracked:['전선은 어디까지 왔을까?','How far has the front moved?'],
flatCheck:['수평면에서 확인하기 ↑','Compare on the flat bed ↑'],
lab:['시뮬레이터','Simulator'],checks:['검증','Verification'],model:['방정식','Equation'],
title:['점성 중력류의 확산과 이동','Viscous gravity currents'],
extra:['더보기','More'],advanced:['초기조건과 비교 설정','Initial film & comparison'],
jump:['조건 조절 ↓','Controls ↓'],backPlot:['그래프 ↑','Plots ↑'],
trace:['전선 위치와 수평면 반경 추적','Front position & flat radius over time'],
tabl:['격자별 결과와 검증 방법','Results by grid and test method'],
theoryMore:['기호와 가정, 수치해석 방법, 참고 문헌','Symbols, assumptions, numerics and sources'],
reset:['↺ 초기화','↺ Reset'],setup:['실험 조건','Experiment'],angle:['경사각 θ','Slope θ'],nu:['동점성계수 ν','Viscosity ν'],radius:['초기 반경 R₀','Initial radius R₀'],grid:['계산 격자','Grid'],shape:['초기 두께 분포','Initial thickness'],edit:['✎  초기조건 그리기','✎  Draw initial film'],compare:['비교 대상 B','Compare against B'],altAngle:['경사각 B','Slope B'],altNu:['동점성계수 B','Viscosity B'],
save:['데이터 ↓','Data ↓'],front:['0.08 mm 등고선','0.08 mm contour'],contours:['추가 등고선','More contours'],vectors:['유속 방향','Flow direction'],slice:['단면 위치','Slice'],orbit:['그래프를 드래그해 시점을 바꿀 수 있다. 높이는 보기 쉽게 확대했다.','Drag to orbit. Height is exaggerated for clarity.'],
vtitle:['기준 실험 검증 · 10초','Benchmark checks at 10 s'],
vlead:['Python으로 재현한 고정 조건의 결과다. 슬라이더와 독립적으로 원형 반경 또는 봉우리 폭 척도 2.70 cm와 동점도 2,000 mm²/s를 사용했다. 두께장과 전선은 10초 시점, 최대 체적 변화는 41개 시각에서 평가했다.','These Python benchmarks fix the cap radius or mound width scale at 2.70 cm and viscosity at 2,000 mm²/s, independently of the sliders. Fields and fronts use the 10 s snapshot. Peak volume drift covers all 41 snapshots.'],
uncertainty:['경사면의 기준해도 수치해다','The inclined reference is numerical'],
unote:['수평면은 자기유사해를 셀 중심에서 비교했다. 경사면은 같은 방법으로 푼 256² 격자값을 셀의 겹치는 면적에 맞춰 평균했다. 이 차이는 격자 민감도를 나타낸다.','The flat test uses the exact similarity solution sampled at cell centers. The incline test averages the 256² solution over each coarse cell by overlap area. This measures grid sensitivity.'],
replay:['기준 실험으로 돌아가기 ↑','Load benchmark ↑'],
mtitle:['지배방정식','Governing equation'],
top:['맨 위로 ↑','Top ↑'],
disclose:['PDE Playground · MECH0790. 문헌 탐색, 코드 작성 및 검증에 OpenAI Codex를 활용했다.','PDE Playground · MECH0790. OpenAI Codex assisted with literature review, programming and verification.'],
penHelp:['X, Y가 각각 0–20 cm인 평면이다. 붓으로 두께를 정하고 드래그하자. 상하·좌우 경계는 주기적으로 이어진다.','Paint thickness on a 20 cm square. Top and bottom connect, as do left and right.'],
brush:['붓 반경','Brush radius'],height:['최대 두께','Peak height'],clear:['전체 지우기','Clear'],apply:['초기조건 적용','Apply & play']
};
const menu={
basis:[['total','전체 두께','Total thickness'],['excess','초과 두께','Excess thickness']],
presets:[['base','경사면','Incline'],['flat','수평면','Flat bed'],['wet','얇은 바탕막','Prewetted bed'],['double','두 액막','Two caps'],['sharp','급경사 · 낮은 점성','Steep · low viscosity']],
views:[['map','두께 분포','Thickness'],['profile','단면','Profile'],['surface','3D','3D'],['time','시공간','Space–time'],['difference','차이','Difference'],['history','체적','Volume']],
shape:[['cap','원형 액막','Circular cap'],['prewet','바탕막 + 봉우리','Prewetted mound'],['gaussian','가우시안','Gaussian'],['twin','두 원형 액막','Two circular caps'],['custom','직접 그린 형상','Drawing']],
compare:[['level','수평면 · 같은 초기조건','Flat · same initial film'],['parameters','경사각·점성 변경','Different slope or viscosity'],['shapes','다른 초기조건','Different initial film'],['grid','다른 격자','Different grid'],['exact','수평면 해석해','Exact · flat bed'],['ai','예측 데이터 불러오기','Load prediction file']],
tools:[['ink','붓','Brush'],['cap','원형','Disk'],['gauss','가우시안','Gaussian'],['erase','지우개','Eraser']]
};
const topics=[
['물리적 가정','Physical assumptions','얇은 뉴턴 유체가 경사면을 따라 흐른다. 바닥은 미끄럼이 없고 자유표면의 전단응력은 0이다. 정수압과 점성력의 균형을 쓰며 관성, 표면장력, 접촉선의 미세 물리는 생략한다. X축은 내리막, Y축은 그에 수직이다.','A thin Newtonian layer flows down a no-slip plane with zero tangential stress at its free surface. Hydrostatic pressure and gravity balance viscous resistance. Inertia, capillarity and microscopic contact-line physics are neglected. The X-axis points downhill and Y runs across the slope.'],
['변수와 차원','Variables and units','d [m]는 면에 수직인 두께, X, Y [m]는 평면 좌표, s [초]는 시간이다. 유효 중력 g′ = 9.81 m/s², 동점도 ν [m²/s], 경사각 θ를 사용한다. K = g′/(3ν) [1/(m·s)]이며 체적 플럭스는 q = Kd³(sin θ eₓ − cos θ ∇d) [m²/s]이다. 화살표는 전체 두께에서 구한 평균 속도 q/d의 방향이다.','The thickness d [m] is normal to the plane, X and Y [m] lie in it, and s is time in seconds. Reduced gravity g′ is 9.81 m/s², ν [m²/s] is kinematic viscosity, and θ is the tilt. K = g′/(3ν) [1/(m·s)]. The volume flux q = Kd³(sin θ eₓ − cos θ ∇d) [m²/s] determines the arrows showing the mean velocity direction q/d for the total film.'],
['계산 척도와 경계','Scales and boundaries','L = 20 cm, H = 4 mm, T = 10 s로 두면 x = X/L, y = Y/L, h = d/H, t = s/T이다. A = KH²T sin θ/L, B = KH³T cos θ/L²이다. 단위 정사각형의 두 방향에 주기 경계를 적용한다. 한쪽을 벗어난 액체는 반대쪽으로 들어온다.','Use L = 20 cm, H = 4 mm and T = 10 s. Then x = X/L, y = Y/L, h = d/H, t = s/T, A = KH²T sin θ/L and B = KH³T cos θ/L². The unit square is periodic in both directions. Fluid leaving one side reappears at the opposite side.'],
['앞쪽이 가팔라지는 이유','Why the front steepens','이류항의 특성속도 3Ah²는 두꺼운 곳에서 더 크다. 경사면에서는 두꺼운 부분이 아래쪽의 얇은 부분을 따라잡고, 얇은 곳에서는 확산계수 Bh³도 작아진다. A/B = (L/H) tan θ이므로 경사를 바꾸면 두 계수의 비가 달라진다. 동점도를 두 배로 하면 두 계수가 함께 절반이 되어 같은 형상에 도달하는 데 두 배의 시간이 든다.','The advective characteristic speed 3Ah² is larger in thicker regions. On a slope, thicker fluid tends to catch up to the thinner front, where diffusivity Bh³ is also small. The ratio A/B = (L/H) tan θ changes with slope. Doubling viscosity halves both coefficients and doubles the time needed to reach the same profile from the same initial state.'],
['수평면의 정확해','Exact solution on a flat bed','무차원 원형 초기조건의 중심은 (0.30, 0.50)이다. 중심에서의 거리 r, 초기 반경 R, 무차원 시간 t = s/T, τ = 1 + 16Bt/(3R²)일 때 h = τ⁻¹ᐟ⁴ [1 − r²τ⁻¹ᐟ⁴/R²]₊¹ᐟ³이다. 대괄호의 아래첨자 +는 음수를 0으로 바꾼다. 수평면 위 원형 액막이 주기 복제와 만나기 전까지 유효하다. 이론상 지지 반경은 Rτ¹ᐟ⁸이며 표시 기준 h = 0.02에서의 반경은 Rτ¹ᐟ⁸ √(1 − 0.02³ τ³ᐟ⁴)이다.','The cap starts at (0.30, 0.50). In scaled coordinates let r be distance from that center, R the initial radius, t = s/T and τ = 1 + 16Bt/(3R²). The solution is h = τ⁻¹ᐟ⁴ [1 − r²τ⁻¹ᐟ⁴/R²]₊¹ᐟ³. The subscript + denotes the positive part. This holds on a flat bed before periodic images interact. The support radius is Rτ¹ᐟ⁸. The displayed h = 0.02 contour has radius Rτ¹ᐟ⁸ √(1 − 0.02³ τ³ᐟ⁴).'],
['이동 경계의 어려움','A moving edge','시간 1차·공간 2차의 비선형 보존식이며 h > 0에서 포물형이다. h = 0에서 확산이 퇴화한다. 원형 액막의 가장자리에서 h는 안쪽 거리의 세제곱근에 비례하므로 미분값이 매우 커진다. 바탕막 실험은 0.4 mm의 액막에 높이 3.6 mm의 매끈한 봉우리를 더해 초기 경계를 없앤다.','This nonlinear conservation law is first order in time and second order in space. It is parabolic where h > 0 and degenerate where h = 0. Near the cap edge, thickness scales as the cube root of inward distance, so the slope becomes singular. The prewetted experiment starts from a smooth 3.6 mm mound on a 0.4 mm film. This removes the initial dry edge.'],
['수치해석 방법','Numerical method','유한체적법으로 이류 플럭스는 MUSCL과 minmod 제한자를 사용하고, 확산 플럭스는 h⁴의 중앙차분으로 계산한다. 매끄러운 단조 구간에서 공간 재구성은 2차이며 극값 근처에서는 1차가 될 수 있다. 시간은 안정 조건에 맞춰 간격을 바꾸는 1차 Forward Euler로 적분한다.','The finite-volume solver reconstructs upwind face values with MUSCL and a minmod limiter, and centers flux differences of h⁴ for diffusion. Reconstruction is second order on smooth monotone intervals and can drop to first order near extrema. Forward Euler is first order in time, with adaptive stability-limited steps.']
];
