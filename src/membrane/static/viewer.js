"use strict";

const $ = id => document.getElementById(id);
const scene = $("scene"), ctx = scene.getContext("2d");
const palette = ["#3868b8", "#65d7c7", "#ffd36b", "#ed785d"];
const groupColors = ["#f2a25c", "#c28afe", "#63d8d0", "#f17f9a", "#bdd782", "#8eb8fa"];
const model = { run: null, state: null, index: 0, vertices: [], faces: [], groups: [], midplane: null, center: [0,0,0], radius: 1, yaw: -0.6, pitch: 0.4, zoom: 1, zStretch: 1, panX: 0, panY: 0, dragging: false, panning: false, drawPending: false, missing: [] };

function error(message) { const e = $("error"); e.textContent = message; e.hidden = false; }
async function getJSON(url) {
  const response = await fetch(url, {cache:"no-store"});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}
function format(value, digits=4) { return value === null || value === undefined || !Number.isFinite(value) ? "—" : Number(value).toPrecision(digits); }
function physicalEnergy(e) { return e.membrane_excess + e.stretch + e.tension + e.boundary + e.external + (e.tail_bend || 0); }
function field(v, key) { return typeof v?.[key] === "number" && Number.isFinite(v[key]) ? v[key] : null; }
function addMetric(parent, name, value) {
  const a = document.createElement("span"), b = document.createElement("span");
  a.textContent = name; b.textContent = value; parent.append(a,b);
}

function buildGeometry() {
  const {mesh, config} = model.run, state = model.state;
  const byId = new Map(state.vertices.map(v => [v.id,v]));
  const index = new Map(mesh.vertices.map((id,i) => [id,i]));
  if (index.size !== mesh.vertices.length) throw new Error("Повторяющиеся ID узлов сетки");
  model.vertices = mesh.vertices.map(id => {
    const v = byId.get(id);
    if (!v) throw new Error(`Отсутствует узел состояния ${id}`);
    return v;
  });
  const triangleData = new Map((state.triangles || []).map(t => [t.id,t]));
  model.faces = mesh.triangles.map(t => {
    const ids = t.vertex_ids.map(id => index.get(id));
    if (ids.some(v => v === undefined)) throw new Error(`Неизвестный узел в треугольнике ${t.id}`);
    return {id:t.id, ids, data:triangleData.get(t.id) || null};
  });
  const faceIndex = new Map(model.faces.map((f,i) => [f.id,i]));
  model.groups = mesh.groups.map((g,i) => ({...g, color:groupColors[i % groupColors.length],
    edges:(g.edge_vertex_ids || []).map(pair => pair.map(id => index.get(id))).filter(pair => pair.every(v => v !== undefined)),
    nodes:(g.vertex_ids || []).map(id => index.get(id)).filter(v => v !== undefined),
    faces:(g.triangle_ids || []).map(id => faceIndex.get(id)).filter(v => v !== undefined)}));
  model.midplane = buildMidplane(model.run.midplane, state.midplane_w);
  $("show-midplane").disabled = !model.midplane;
  if ($("show-midplane").disabled) $("show-midplane").checked = false;
  const positions = model.vertices.map(v => v.X);
  const min = [0,1,2].map(k => Math.min(...positions.map(p => p[k])));
  const max = [0,1,2].map(k => Math.max(...positions.map(p => p[k])));
  model.center = min.map((v,k) => (v+max[k])/2);
  model.radius = Math.max(...max.map((v,k) => v-min[k]))/2 || 1;
  const missing = [];
  for (const key of ["Y","h","alpha","J_n_lump","tilt_norm"]) {
    const count = model.vertices.filter(v => v[key] === undefined).length;
    if (count) missing.push(`${key}: нет у ${count} из ${model.vertices.length} узлов`);
  }
  for (const key of ["J_n"]) {
    const count = model.faces.filter(f => f.data?.[key] === undefined).length;
    if (count) missing.push(`${key}: нет у ${count} из ${model.faces.length} треугольников`);
  }
  model.missing = missing;
  const note = $("missing-fields");
  note.hidden = missing.length === 0;
  note.textContent = missing.length ? `Отсутствуют поля: ${missing.join("; ")}. Для них окраска или поверхность недоступна.` : "";
  $("show-terminal").disabled = model.vertices.some(v => !Array.isArray(v.Y));
  if ($("show-terminal").disabled) $("show-terminal").checked = false;
  const selected = $("color-field").value;
  updateLegend(selected, config);
}

// Current mid surface M_k = P0_k + w_k nu0_k, nu0 = normalized sum of the
// reference face normals at each node (as in midplane.py).
function buildMidplane(doc, w) {
  if (!doc) return null;
  const P = doc.vertices, faces = doc.triangles, normals = P.map(() => [0,0,0]);
  for (const [a,b,c] of faces) {
    const u = [0,1,2].map(k => P[b][k]-P[a][k]), v = [0,1,2].map(k => P[c][k]-P[a][k]);
    const n = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]];
    for (const i of [a,b,c]) for (let k=0;k<3;k++) normals[i][k] += n[k];
  }
  const points = P.map((p,i) => {
    const n = normals[i], length = Math.hypot(...n) || 1, s = Array.isArray(w) ? w[i] : 0;
    return p.map((x,k) => x + s*n[k]/length);
  });
  return {points, faces};
}

function scalar(face, kind) {
  const v = face.ids.map(i => model.vertices[i]);
  const average = key => {
    const values = v.map(x => field(x,key));
    return values.some(x => x === null) ? null : values.reduce((a,b) => a+b,0)/3;
  };
  if (kind === "h") return average("h");
  if (kind === "tilt") return average("tilt_norm");
  if (kind === "alpha") return average("alpha");
  if (kind === "thickness-margin") {
    const values = v.map(x => field(x,"h"));
    return values.some(x => x === null) ? null : Math.min(...values) - model.run.config.numerics.h_min;
  }
  if (kind === "splay") return field(face.data,"J_n");
  return null;
}
function updateLegend(kind, config) {
  const descriptions = {
    h:"h = h₀ − h₀α + h₀² Jₙˡᵘᵐᵖ/2 · nm",
    alpha:"α = (a − a₀)/a₀, узловое среднее · 1",
    splay:"Jₙ = −∇ₛ·n на треугольнике · nm⁻¹",
    tilt:"|n − N|, узловое среднее · 1",
    "thickness-margin":`min(hᵢ) − h_min на треугольнике, h_min = ${format(config.numerics.h_min)} nm · порог > 0`
  };
  const values = model.faces.map(f => scalar(f,kind)).filter(v => v !== null);
  const legend = $("color-legend"); legend.replaceChildren();
  const description = document.createElement("div"); description.textContent = descriptions[kind]; legend.append(description);
  if (!values.length) { const line=document.createElement("div"); line.textContent="Поле отсутствует"; legend.append(line); model.colorRange=null; return; }
  const min=Math.min(...values), max=Math.max(...values);
  model.colorRange=[min,max];
  const bar=document.createElement("div"); bar.className="legend-bar";
  const labels=document.createElement("div"); labels.className="legend-labels";
  const left=document.createElement("span"), right=document.createElement("span");
  left.textContent=format(min); right.textContent=format(max); labels.append(left,right);
  legend.append(bar,labels);
}
function hexRGB(hex) { return [1,3,5].map(i => parseInt(hex.slice(i,i+2),16)); }
function color(value) {
  if (value === null || !model.colorRange) return "#71869a";
  const [low,high]=model.colorRange;
  const x=Math.max(0,Math.min(1,(value-low)/(high-low || 1)))*(palette.length-1);
  const i=Math.min(palette.length-2,Math.floor(x)), t=x-i;
  const a=hexRGB(palette[i]), b=hexRGB(palette[i+1]);
  return `rgb(${a.map((v,k) => Math.round(v+(b[k]-v)*t)).join(",")})`;
}
function canvasSize(canvas) {
  const rect=canvas.getBoundingClientRect(), dpr=Math.min(window.devicePixelRatio || 1,2);
  const w=Math.max(1,Math.round(rect.width*dpr)), h=Math.max(1,Math.round(rect.height*dpr));
  if(canvas.width!==w || canvas.height!==h){canvas.width=w;canvas.height=h;}
  return {w,h,dpr};
}
function project(point,w,h) {
  const x=point[0]-model.center[0], y=point[1]-model.center[1], z=(point[2]-model.center[2])*model.zStretch;
  const cy=Math.cos(model.yaw), sy=Math.sin(model.yaw), cp=Math.cos(model.pitch), sp=Math.sin(model.pitch);
  const xr=cy*x-sy*y, yr=sy*x+cy*y;
  const scale=Math.min(w,h)*0.42*model.zoom/model.radius;
  return [w/2+xr*scale+model.panX,h/2-(z*cp-yr*sp)*scale+model.panY,yr*cp+z*sp];
}
function drawLine(a,b,stroke,width=1) {
  ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.stroke();
}
function drawScene() {
  model.drawPending=false;
  const {w,h,dpr}=canvasSize(scene); ctx.clearRect(0,0,w,h);
  if(!model.state) return;
  const X=model.vertices.map(v => project(v.X,w,h));
  const Y=model.vertices.map(v => Array.isArray(v.Y) ? project(v.Y,w,h) : null);
  const kind=$("color-field").value, opacity=Number($("opacity").value)/100;
  const triangles=[];
  for(const face of model.faces) {
    const shade=color(scalar(face,kind));
    if($("show-neutral").checked) triangles.push({points:face.ids.map(i=>X[i]), color:shade, alpha:opacity});
    if($("show-terminal").checked && face.ids.every(i=>Y[i])) triangles.push({points:face.ids.map(i=>Y[i]), color:shade, alpha:opacity*0.37});
  }
  if($("show-midplane").checked && model.midplane) {
    const M=model.midplane.points.map(p=>project(p,w,h));
    for(const f of model.midplane.faces) triangles.push({points:f.map(i=>M[i]), color:"#7ad37a", alpha:opacity*0.3});
  }
  triangles.sort((a,b)=>a.points.reduce((v,p)=>v+p[2],0)-b.points.reduce((v,p)=>v+p[2],0));
  for(const t of triangles) {
    ctx.beginPath();ctx.moveTo(t.points[0][0],t.points[0][1]);
    ctx.lineTo(t.points[1][0],t.points[1][1]);ctx.lineTo(t.points[2][0],t.points[2][1]);ctx.closePath();
    ctx.globalAlpha=t.alpha;ctx.fillStyle=t.color;ctx.fill();
  }
  ctx.globalAlpha=1;
  if($("show-directors").checked) {
    const step=Math.max(1,Math.ceil(model.vertices.length/240));
    const length=model.radius*0.1;
    for(let i=0;i<model.vertices.length;i+=step) {
      const v=model.vertices[i], tip=project(v.X.map((x,k)=>x+v.n[k]*length),w,h);
      drawLine(X[i],tip,"#eef9edcc",Math.max(1,dpr));
      ctx.beginPath();ctx.arc(tip[0],tip[1],1.5*dpr,0,2*Math.PI);ctx.fillStyle="#eef9ed";ctx.fill();
    }
  }
  for(const group of model.groups) {
    if(!$("group-"+group.id)?.checked) continue;
    for(const edge of group.edges) drawLine(X[edge[0]],X[edge[1]],group.color,2*dpr);
    if(group.edges.length===0) for(const i of group.nodes) {
      ctx.beginPath();ctx.arc(X[i][0],X[i][1],2*dpr,0,2*Math.PI);ctx.fillStyle=group.color;ctx.fill();
    }
    for(const faceIndex of group.faces) {
      const points=model.faces[faceIndex].ids.map(i=>X[i]);
      ctx.beginPath();ctx.moveTo(points[0][0],points[0][1]);
      ctx.lineTo(points[1][0],points[1][1]);ctx.lineTo(points[2][0],points[2][1]);ctx.closePath();
      ctx.strokeStyle=group.color;ctx.lineWidth=0.7*dpr;ctx.stroke();
    }
  }
  drawScaleBar(w,h,dpr);
  if($("show-fixings").checked) {
    const rules=model.run.config.boundary_conditions;
    for(const rule of rules) {
      if(!rule.type.startsWith("fix_")) continue;
      const group=model.groups.find(g=>g.id===rule.group);
      if(!group) continue;
      for(const i of group.nodes) {
        const p=X[i], r=rule.type==="fix_director"?2.2:3.2;
        ctx.beginPath();ctx.arc(p[0],p[1],r*dpr,0,2*Math.PI);
        ctx.fillStyle=rule.type==="fix_director"?"#f8f0a0":"#ffffff";ctx.fill();
      }
    }
  }
}
function niceLength(target) {
  const magnitude=Math.pow(10,Math.floor(Math.log10(target)));
  for(const step of [1,2,5,10]) if(step*magnitude>=target) return step*magnitude;
  return 10*magnitude;
}
function drawScaleBar(w,h,dpr) {
  const pxPerUnit=Math.min(w,h)*0.42*model.zoom/model.radius;
  const targetPx=120*dpr;
  const length=niceLength(targetPx/pxPerUnit);
  const barPx=length*pxPerUnit;
  const x1=w-40*dpr, x0=x1-barPx, y=50*dpr;
  ctx.strokeStyle="#eef9ed";ctx.lineWidth=2*dpr;
  ctx.beginPath();ctx.moveTo(x0,y);ctx.lineTo(x1,y);ctx.stroke();
  for(const x of [x0,x1]) {ctx.beginPath();ctx.moveTo(x,y-5*dpr);ctx.lineTo(x,y+5*dpr);ctx.stroke();}
  ctx.fillStyle="#eef9ed";ctx.font=`${12*dpr}px Segoe UI`;ctx.textAlign="right";ctx.textBaseline="bottom";
  ctx.fillText(`${format(length,3)} nm`,x1,y-8*dpr);
  ctx.textAlign="left";
}
function queueDraw() { if(!model.drawPending){model.drawPending=true;requestAnimationFrame(drawScene);} }

function showGroups() {
  const root=$("groups");root.replaceChildren();
  for(const g of model.groups) {
    const label=document.createElement("label");label.className="group-row";
    const input=document.createElement("input");input.type="checkbox";input.checked=true;input.id="group-"+g.id;input.addEventListener("change",queueDraw);
    const swatch=document.createElement("span");swatch.className="swatch";swatch.style.background=g.color;
    const rules=model.run.config.boundary_conditions.filter(r=>r.group===g.id).map(r=>r.type).join(", ");
    const name=document.createElement("span");name.textContent=`${g.id} · ${g.kind}${rules ? " · "+rules : ""}`;
    label.append(input,swatch,name);root.append(label);
  }
}
function tubeRingRadius(groupId) {
  const group=model.groups.find(g=>g.id===groupId);
  if(!group || !group.nodes.length) return null;
  const sum=group.nodes.reduce((s,i)=>{const X=model.vertices[i].X; return s+Math.hypot(X[0],X[1]);},0);
  return sum/group.nodes.length;
}
function showMetrics() {
  const entry=model.run.trajectory.states[model.index], d=entry.diagnostics, root=$("diagnostics");root.replaceChildren();
  addMetric(root,"Целевая энергия",entry.energy ? `${format(entry.energy.total)} kT` : "не вычислена");
  addMetric(root,"Очищенная физическая энергия",entry.energy ? `${format(physicalEnergy(entry.energy))} kT` : "не вычислена");
  const tubeLength=model.run.config.initialization.mode==="generate_tube" ? model.run.config.geometry.tube_length : null;
  if(tubeLength) {
    addMetric(root,"Энергия на длину трубы",entry.energy ? `${format(entry.energy.total/tubeLength)} kT/nm` : "не вычислена");
    const outerR=tubeRingRadius("outer_leaflet_top"), innerR=tubeRingRadius("inner_leaflet_top");
    if(outerR!==null) addMetric(root,"Радиус внешнего монослоя (верх)",`${format(outerR)} nm`);
    if(innerR!==null) addMetric(root,"Радиус внутреннего монослоя (верх)",`${format(innerR)} nm`);
  }
  addMetric(root,"Толщина: запас",`${format(d.thickness_margin_min)} nm`);
  addMetric(root,"Качество: минимум",format(d.triangle_quality_min));
  addMetric(root,"Градиент X",format(d.force_max));
  addMetric(root,"Градиент n",format(d.director_torque_max));
  addMetric(root,"Зазор контакта max|g|",d.contact_gap_max===undefined || d.contact_gap_max===null ? "—" : `${format(d.contact_gap_max)} nm`);
  addMetric(root,"Множитель числа липидов s",Array.isArray(d.lipid_scale)?d.lipid_scale.map(v=>format(v,6)).join(", "):format(d.lipid_scale,6));
  addMetric(root,"Складки хвостов",d.tail_fold_count===undefined || d.tail_fold_count===null ? "—" : `${d.tail_fold_count} (${format(d.tail_fold_area,3)} nm²)`);
  const kkt=model.run.trajectory.kkt;
  if(kkt && model.index===model.run.trajectory.states.length-1) {
    addMetric(root,"KKT: градиент X",format(kkt.force_max));
    addMetric(root,"KKT: градиент n",format(kkt.director_torque_max));
  }
  addMetric(root,"Самопересечения",d.self_intersections===null?"не проверено":String(d.self_intersections));
  addMetric(root,"Глубина пересечения",format(d.intersection_depth_max));
  $("state-meta").textContent=`Стадия: ${entry.stage} · итерация: ${entry.iteration} · ID: ${entry.state_id}`;
}
function chart(canvas, series, selected, empty) {
  const c=canvas.getContext("2d"),{w,h,dpr}=canvasSize(canvas);c.clearRect(0,0,w,h);
  const left=32*dpr,right=w-12*dpr,top=13*dpr,bottom=h-26*dpr;
  c.strokeStyle="#3d5369";c.lineWidth=dpr;c.beginPath();c.moveTo(left,top);c.lineTo(left,bottom);c.lineTo(right,bottom);c.stroke();
  const available=series.flatMap(s=>s.values.filter(v=>v!==null && Number.isFinite(v)));
  if(!available.length){c.fillStyle="#91a8bb";c.font=`${12*dpr}px Segoe UI`;c.fillText(empty,left+12*dpr,(top+bottom)/2);return;}
  let lo=Math.min(...available),hi=Math.max(...available);
  if(lo===hi){lo-=Math.abs(lo)*0.1+0.1;hi+=Math.abs(hi)*0.1+0.1;}
  const count=Math.max(...series.map(s=>s.values.length));
  const px=i=>left+(right-left)*i/Math.max(1,count-1), py=v=>bottom-(v-lo)/(hi-lo)*(bottom-top);
  c.fillStyle="#a4b6c7";c.font=`${10*dpr}px Segoe UI`;c.fillText(format(hi,3),2*dpr,top+8*dpr);c.fillText(format(lo,3),2*dpr,bottom);
  c.strokeStyle="#ffffff55";c.beginPath();c.moveTo(px(selected),top);c.lineTo(px(selected),bottom);c.stroke();
  for(const s of series){c.strokeStyle=s.color;c.lineWidth=2*dpr;c.beginPath();let open=false;
    s.values.forEach((v,i)=>{if(v===null || !Number.isFinite(v)){open=false;return;}if(open)c.lineTo(px(i),py(v));else c.moveTo(px(i),py(v));open=true;});c.stroke();}
  for(const s of series){c.fillStyle=s.color;s.values.forEach((v,i)=>{if(v===null || !Number.isFinite(v))return;c.beginPath();c.arc(px(i),py(v),2.5*dpr,0,2*Math.PI);c.fill();});}
  let x=left;for(const s of series){c.fillStyle=s.color;c.fillRect(x,bottom+10*dpr,8*dpr,3*dpr);x+=12*dpr;c.fillStyle="#bdcbd6";c.fillText(s.label,x,bottom+15*dpr);x+=c.measureText(s.label).width+14*dpr;}
}
function showCharts(){
  const entries=model.run.trajectory.states;
  chart($("energy-chart"),[
    {label:"целевая",color:"#75d8cb",values:entries.map(e=>e.energy?.total ?? null)},
    {label:"физическая",color:"#efc575",values:entries.map(e=>e.energy ? physicalEnergy(e.energy) : null)}
  ],model.index,"Энергия ещё не вычислена");
  if($("chart-mode").value==="gradient") {
    chart($("diagnostic-chart"),[
      {label:"∇X · kT/nm",color:"#75d8cb",values:entries.map(e=>e.diagnostics.force_max)},
      {label:"∇n · kT",color:"#efc575",values:entries.map(e=>e.diagnostics.director_torque_max)}
    ],model.index,"Градиент ещё не вычислен");
  } else {
    const t=model.run.config.tolerances;
    const deficit=(value,limit)=>value===null ? null : Math.max(0,limit-value);
    chart($("diagnostic-chart"),[
      {label:"толщина · nm",color:"#75d8cb",values:entries.map(e=>deficit(e.diagnostics.thickness_margin_min,t.thickness_margin))},
      {label:"глубина пересечения · nm",color:"#ae9ef5",values:entries.map(e=>e.diagnostics.intersection_depth_max)},
      {label:"зазор контакта · nm",color:"#7ad37a",values:entries.map(e=>e.diagnostics.contact_gap_max ?? null)}
    ],model.index,"Нарушения ещё не измерены");
  }
}
async function selectState(index){
  const state=await getJSON(`/api/state?index=${index}`);
  model.index=index;model.state=state;buildGeometry();showMetrics();showCharts();queueDraw();
}
async function load(){
  model.run=await getJSON("/api/run");
  const select=$("state-select");select.replaceChildren();
  model.run.trajectory.states.forEach((s,i)=>{const o=document.createElement("option");o.value=i;o.textContent=`${i+1}. ${s.stage} · ${s.iteration} · ${s.state_id}`;select.append(o);});
  const trajectory=model.run.trajectory;
  $("run-status").textContent=`строгий: ${trajectory.status} · KKT: ${trajectory.kkt?.status ?? "не оценён"}${trajectory.stop_reason ? " · "+trajectory.stop_reason : ""} · ${model.run.mesh.vertices.length} узлов · ${model.run.mesh.triangles.length} треугольников`;
  await selectState(0);showGroups();queueDraw();
}

$("state-select").addEventListener("change",()=>selectState(Number($("state-select").value)).catch(e=>error(e.message)));
function download(blob,name){const url=URL.createObjectURL(blob),a=document.createElement("a");a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);}
$("download-state").addEventListener("click",()=>{if(model.state)download(new Blob([JSON.stringify(model.state,null,2)],{type:"application/json"}),`${model.state.state_id}.json`);});
$("download-image").addEventListener("click",()=>{if(model.state)scene.toBlob(blob=>{if(blob)download(blob,`${model.state.state_id}.png`);},"image/png");});
$("chart-mode").addEventListener("change",showCharts);
$("color-field").addEventListener("change",()=>{updateLegend($("color-field").value,model.run.config);queueDraw();});
for(const id of ["show-neutral","show-terminal","show-midplane","show-directors","show-fixings"]) $(id).addEventListener("change",queueDraw);
$("opacity").addEventListener("input",()=>{$("opacity-value").textContent=$("opacity").value+"%";queueDraw();});
$("z-stretch").addEventListener("input",()=>{model.zStretch=Number($("z-stretch").value);$("z-stretch-value").textContent=model.zStretch+"×";queueDraw();});
scene.addEventListener("pointerdown",e=>{model.dragging=true;model.panning=e.shiftKey||e.button===1;scene.setPointerCapture(e.pointerId);model.lastX=e.clientX;model.lastY=e.clientY;});
scene.addEventListener("pointermove",e=>{if(!model.dragging)return;
  const dx=e.clientX-model.lastX,dy=e.clientY-model.lastY,dpr=Math.min(window.devicePixelRatio||1,2);
  if(model.panning){model.panX+=dx*dpr;model.panY+=dy*dpr;}
  else{model.yaw+=dx*0.008;model.pitch=Math.max(-1.55,Math.min(1.55,model.pitch+dy*0.008));}
  model.lastX=e.clientX;model.lastY=e.clientY;queueDraw();});
scene.addEventListener("pointerup",()=>{model.dragging=false;model.panning=false;});
scene.addEventListener("pointercancel",()=>{model.dragging=false;model.panning=false;});
scene.addEventListener("wheel",e=>{e.preventDefault();model.zoom=Math.max(0.2,Math.min(12,model.zoom*Math.exp(-e.deltaY*0.001)));queueDraw();},{passive:false});
scene.addEventListener("dblclick",()=>{model.yaw=-0.6;model.pitch=0.4;model.zoom=1;model.zStretch=1;model.panX=0;model.panY=0;$("z-stretch").value=1;$("z-stretch-value").textContent="1×";queueDraw();});
window.addEventListener("resize",()=>{queueDraw();if(model.run)showCharts();});
load().catch(e=>error(e.message));
