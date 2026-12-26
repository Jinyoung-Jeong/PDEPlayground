'use strict';
const words={
lab:['시뮬레이터','Simulator'],checks:['검증','Verification'],model:['방정식','Equation'],
title:['경사면에서 액막은 어떻게 퍼질까?','How does a film spread downhill?'],
lead:['표면이 평평할 때와 기울었을 때의 액막 두께를 비교해 보자. 오른쪽으로 경사면을 내려가는 액체가 가장 두꺼운 곳은 어디일까?','Compare the same release on a flat surface and an incline. With downhill pointing right, where does the thickest part of the film move?'],
reset:['↺ 초기화','↺ Reset'],setup:['실험 조건','Experiment'],angle:['경사각 θ','Slope θ'],nu:['동점성계수 ν','Viscosity ν'],radius:['초기 반경 R₀','Initial radius R₀'],grid:['계산 격자','Grid'],shape:['초기 두께 분포','Initial thickness'],edit:['✎  초기조건 그리기','✎  Draw initial film'],compare:['비교 대상 B','Compare against B'],altAngle:['경사각 B','Slope B'],altNu:['동점성계수 B','Viscosity B'],
save:['데이터 ↓','Data ↓'],front:['전선 0.08 mm','Front at 0.08 mm'],contours:['등고선','Contours'],vectors:['평균 유속 방향','Mean flow direction'],slice:['단면 위치','Slice'],orbit:['그래프를 드래그해 시점을 바꿀 수 있다. 높이는 보기 쉽게 확대했다.','Drag to orbit. Height is exaggerated for clarity.'],
vtitle:['무엇을 검증했을까?','What do the checks establish?'],
vlead:['표는 아래 기준 실험을 Python으로 다시 계산한 결과다. 위 슬라이더와 무관하게 초기 반경 2.70 cm, ν = 2,000 mm²/s, 마지막 시각 10 s를 사용했다.','These fixed Python benchmarks use a circular cap with radius 2.70 cm and ν = 2,000 mm²/s at 10 s. The sliders above do not change the table.'],
uncertainty:['경사면의 기준해도 수치해다','The inclined reference is numerical'],
unote:['수평면은 자기유사해를 셀 중심에서 비교했다. 경사면은 같은 방법으로 푼 256² 격자값을 셀의 겹치는 면적에 맞춰 평균했다. 이 차이는 격자 민감도를 나타낸다.','The flat test uses the exact similarity solution sampled at cell centers. The incline test averages the 256² solution over each coarse cell by overlap area. This measures grid sensitivity.'],
replay:['기준 실험으로 돌아가기 ↑','Load benchmark ↑'],
mtitle:['두께가 흐름을 결정한다','How thickness controls the flow'],
top:['맨 위로 ↑','Top ↑'],
disclose:['PDE Playground · MECH0790. 문헌 탐색, 코드 작성 및 검증에 OpenAI Codex를 활용했다.','PDE Playground · MECH0790. OpenAI Codex assisted with literature review, programming and verification.'],
penHelp:['x, y가 각각 0–20 cm인 평면이다. 붓으로 두께를 정하고 드래그하자. 상하·좌우 경계는 주기적으로 이어진다.','Paint thickness on a 20 cm square. Top and bottom connect, as do left and right.'],
brush:['붓 반경','Brush radius'],height:['최대 두께','Peak height'],clear:['전체 지우기','Clear'],apply:['초기조건 적용','Apply & play']
};
const menu={
presets:[['base','경사면','Incline'],['flat','수평면','Flat bed'],['wet','얇은 바탕막','Prewetted bed'],['double','두 액막','Two caps'],['sharp','낮은 점성','Low viscosity']],
views:[['map','두께 분포','Thickness'],['surface','3D 표면','3D surface'],['profile','단면','Profile'],['time','시공간','Space–time'],['difference','차이','Difference'],['history','체적','Volume']],
shape:[['cap','원형 액막','Circular cap'],['prewet','바탕막 + 봉우리','Prewetted mound'],['gaussian','가우시안','Gaussian'],['twin','두 원형 액막','Two circular caps'],['custom','직접 그린 형상','Drawing']],
compare:[['level','수평면 · 같은 초기조건','Flat · same initial film'],['parameters','경사각·점성 변경','Different slope or viscosity'],['shapes','다른 초기조건','Different initial film'],['grid','다른 격자','Different grid'],['exact','수평면 해석해','Exact · flat bed'],['ai','예측 데이터 불러오기','Load prediction file']],
tools:[['ink','붓','Brush'],['cap','원형','Disk'],['gauss','가우시안','Gaussian'],['erase','지우개','Eraser']]
};
const topics=[
['물리적 가정','Physical assumptions','얇은 뉴턴 유체가 경사면을 따라 흐른다. 바닥은 미끄럼이 없고 자유표면의 전단응력은 0이다. 정수압과 점성력의 균형을 쓰며 관성, 표면장력, 접촉선의 미세 물리는 생략한다. x축은 내리막, y축은 그에 수직이다.','A thin Newtonian layer flows down a no-slip plane with zero tangential stress at its free surface. Hydrostatic pressure and gravity balance viscous resistance. Inertia, capillarity and microscopic contact-line physics are neglected. The x-axis points downhill and y runs across the slope.'],
['변수와 차원','Variables and units','h [m]는 면에 수직인 두께, t [s]는 시간, ∇는 면 위 공간 미분이다. g′ = 9.81 m/s², ν [m²/s]는 동점성계수, θ는 경사각이다. K = g′/(3ν) [1/(m·s)]. 체적 플럭스는 q = Kh³(sin θ eₓ − cos θ ∇h) [m²/s]이고, 유속 화살표는 q/h의 방향이다.','h [m] measures thickness normal to the plane, t [s] denotes time and ∇ acts in the plane. Reduced gravity g′ is 9.81 m/s², ν [m²/s] is kinematic viscosity, and θ is the tilt. K = g′/(3ν) [1/(m·s)]. The volume flux q = Kh³(sin θ eₓ − cos θ ∇h) [m²/s] sets the direction of the depth-averaged velocity q/h.'],
['계산 척도와 경계','Scales and boundaries','L = 20 cm, H = 4 mm, T = 10 s로 나눈 단위 정사각형에서 계산한다. A = KH²T sin θ/L, B = KH³T cos θ/L²이다. 두 방향 모두 주기 경계라서 가장자리를 벗어난 액체는 반대쪽으로 들어온다. 전선은 h = 0.08 mm로 표시하는 근사 경계다.','Scale length, height and time by L = 20 cm, H = 4 mm and T = 10 s. Then A = KH²T sin θ/L and B = KH³T cos θ/L². The unit square is periodic in both directions. Fluid leaving a side returns on its opposite side. The displayed front is the 0.08 mm contour.'],
['수평면의 정확해','Exact solution on a flat bed','무차원 원형 초기조건의 중심은 (0.30, 0.50)이다. 중심에서의 거리 r, 초기 반경 R, 무차원 시간 s = t/T, τ = 1 + 16Bs/(3R²)일 때 h/H = τ⁻¹ᐟ⁴ [1 − r²τ⁻¹ᐟ⁴/R²]₊¹ᐟ³이다. 대괄호의 아래첨자 +는 음수를 0으로 바꾼다. 이 해는 θ = 0인 원형 액막에만 적용한다.','The cap starts at (0.30, 0.50). In scaled coordinates let r be distance from that center, R the initial radius, s = t/T and τ = 1 + 16Bs/(3R²). The solution is h/H = τ⁻¹ᐟ⁴ [1 − r²τ⁻¹ᐟ⁴/R²]₊¹ᐟ³. The subscript + denotes the positive part. This formula applies only to the cap at zero tilt.'],
['이동 경계의 어려움','A moving edge','두께가 0에 가까워지면 유효 확산계수도 0에 가까워진다. 원형 액막의 가장자리에서 h는 안쪽 거리의 세제곱근에 비례하므로 미분값이 매우 커진다. 바탕막 실험은 0.4 mm의 액막에 높이 3.6 mm의 매끈한 봉우리를 더해 초기 경계를 없앤다.','The effective diffusivity vanishes as the film dries. Near the cap edge, thickness scales as the cube root of inward distance, so the slope becomes singular. The prewetted experiment starts from a smooth 3.6 mm mound on a 0.4 mm film. This removes the initial dry edge.'],
['수치해석 방법','Numerical method','유한체적법으로 이류 플럭스는 MUSCL과 minmod 제한자를 사용하고, 확산 플럭스는 h⁴의 중앙차분으로 계산한다. 매끄러운 곳의 공간 재구성은 2차다. 시간은 안정 조건에 맞춰 간격을 바꾸는 1차 Forward Euler로 적분한다.','The finite-volume solver reconstructs upwind face values with MUSCL and a minmod limiter, and centers flux differences of h⁴ for diffusion. Reconstruction is second order in smooth regions. Forward Euler is first order in time, with adaptive stability-limited steps.']
];
