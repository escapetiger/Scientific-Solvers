"use strict";

const id = key => document.getElementById(key);
const data = JSON.parse(id("data").textContent);
const methods = data.order;
const labels = {
  poisson:"Poisson", heat:"Heat", transport:"Transport",
  id:"In distribution", ood_parameter:"Parameter shift", ood_condition:"Condition shift", ood_geometry:"Geometry shift",
  neural:"Neural", corrected:"Global correction", classical:"Classical", hybrid:"Hybrid", ref:"Analytic",
  reject:"Rejection", recover:"Correction loss", exhaust:"Exhaustion", cancel:"Cancellation", timeout:"Timeout"
};
const tones = {classical:"#364a6c", neural:"#b64e24", corrected:"#516de3", hybrid:"#007563", ref:"#10232c"};
const models = {poisson:"−κ Δu = f",heat:"∂ₜu − κ Δu = 0",transport:"∂ₜu + c ∂ₓu = 0"};
const colors = [[246,247,221],[122,200,191],[30,145,137],[23,84,106],[22,44,67]];
const residuals = [[30,86,140],[107,171,199],[246,245,238],[237,171,120],[172,64,34]];
const fmt = (v,places=4) => v == null ? "—" : (Math.abs(v)<10**(-places) && v !== 0 ? v.toExponential(2) : v.toFixed(places));
const pct = v => v == null ? "—" : fmt(100*v,3)+"%";
const secs = v => v == null ? "unmeasured" : fmt(1000*v,2)+" ms";
const clamp = (x,lo,hi) => Math.min(hi,Math.max(x,lo));
const unique = items => Array.from(new Set(items));
const set = (key,str) => {id(key).textContent=str;};
const current = {g:null,method:"hybrid",frame:0,fields:{},tiles:null};
const node = (tag,text,kind) => {
  const e=document.createElement(tag);
  if(text!=null) e.textContent=text;
  if(kind) e.className=kind;
  return e;
};

function options(key,values) {
  const select=id(key), previous=select.value;
  select.replaceChildren(...values.map(([value,name])=>new Option(name,String(value))));
  if(values.some(([value])=>String(value)===previous)) select.value=previous;
}
function buttons(key,values,selected,change) {
  const group=id(key);
  // Retain focus across time and route changes.
  const active=group.contains(document.activeElement) ? document.activeElement.dataset.value : null;
  group.replaceChildren();
  for(const [k,text] of values){
    const button=node("button",text);
    button.type="button";
    button.dataset.value=String(k);
    button.setAttribute("aria-pressed",String(k===selected));
    button.onclick=()=>change(k);
    group.append(button);
    if(active===String(k)) button.focus({preventScroll:true});
  }
}
function unpack(text) {
  const bin=atob(text);
  const a=Uint8Array.from(bin,s=>s.charCodeAt(0));
  const view=new DataView(a.buffer);
  return Float64Array.from({length:bin.length/8},(_,i)=>view.getFloat64(8*i,true));
}

function analytic(x,y) {
  const g=current.g,p=g.parameters,t=g.times[current.frame],pi=Math.PI;
  if(g.benchmark==="transport"){
    const q=2*pi*(x-p.c*t/p.L-p.phase);
    return p.A*(Math.sin(q)+p.beta*Math.sin(2*q))+p.gamma*Math.sin(3*q);
  }
  const a=p.kappa*pi*pi*t;
  const first=g.benchmark==="poisson"?1/p.kappa:Math.exp(-a*(1+1/(p.L*p.L)));
  const second=g.benchmark==="poisson"?1/p.kappa:Math.exp(-a*(1+4/(p.L*p.L)));
  return p.b+p.A*Math.sin(pi*y)*(first*Math.sin(pi*x)+p.beta*second*Math.sin(2*pi*x));
}
function valueAt(method,x,y) {
  if(method==="ref") return analytic(x,y);
  const field=current.fields[method][current.frame];
  if(!field) return null;
  if(current.g.benchmark==="transport") return field[Math.min(511,Math.floor(512*x))];
  const ix=Math.min(Math.floor(x*32),31),iy=Math.min(Math.floor(y*32),31);
  const a=32*x-ix,b=32*y-iy,origin=33*iy+ix;
  // Diagonal from (0,0) to (1,1) in each square of the verified triangulation.
  return a>=b ? field[origin]*(1-a)+field[origin+1]*(a-b)+field[origin+34]*b
              : field[origin]*(1-b)+field[origin+33]*(b-a)+field[origin+34]*a;
}
function definitions(element,pairs) {
  const terms=[];
  for(const [name,value,hint] of pairs){
    const item=node("div"),def=node("dd",value);
    if(hint) def.append(node("small",hint));
    item.append(node("dt",name),def);
    terms.push(item);
  }
  element.replaceChildren(...terms);
}
function palette(scheme) {
  const a=new Uint8ClampedArray(1024*4);
  for(let i=0;i<1024;i++){
    const u=i/1023*(scheme.length-1);
    const k=Math.min(scheme.length-2,Math.floor(u));
    for(let j=0;j<3;j++) a[4*i+j]=scheme[k][j]+(u-k)*(scheme[k+1][j]-scheme[k][j]);
    a[4*i+3]=255;
  }
  return new Uint32Array(a.buffer);
}
const sea=palette(colors),balance=palette(residuals);
function scale(idName,pair,symmetric=false) {
  const ticks=symmetric?[pair[0],0,pair[1]]:pair;
  id(idName).replaceChildren(...ticks.map(v=>node("span",fmt(v,4))));
}
function raster(name,buffer,limits,colors,w,h) {
  const image=document.createElement("canvas");
  image.width=w;
  image.height=h;
  const ctx=image.getContext("2d"),target=ctx.createImageData(w,h);
  const pixels=new Uint32Array(target.data.buffer);
  const size=limits[1]-limits[0];
  for(let i=0;i<buffer.length;i++) {
    const fraction=size===0 ? 0.5 : (buffer[i]-limits[0])/size;
    pixels[i]=colors[clamp(Math.round(1023*fraction),0,1023)];
  }
  ctx.putImageData(target,0,0);
  const dest=id(name);
  dest.width=w;
  dest.height=h;
  return [name,image];
}
function maps() {
  const {g,method}=current;
  const empty=!current.fields[method].length;
  id("missing").hidden=!empty;
  id("maps").hidden=g.benchmark==="transport" || empty;
  id("heightControl").hidden=g.benchmark==="transport";
  id("mapCaption").hidden=id("maps").hidden;
  current.tiles=null;
  if(id("maps").hidden) return;
  set("selected",labels[method]+" · P1");
  const width=Math.round(368*g.parameters.L), height=368;
  const exact=new Float64Array(width*height),computed=new Float64Array(width*height),err=new Float64Array(width*height);
  let min=Infinity,max=-Infinity,delta=0;
  for(let j=0;j<height;j++) {
    const y=1-(j+0.5)/height;
    for(let i=0;i<width;i++){
      const n=j*width+i, x=(i+0.5)/width;
      const a=analytic(x,y), b=valueAt(method,x,y);
      exact[n]=a;
      computed[n]=b;
      err[n]=b-a;
      min=Math.min(min,a,b);
      max=Math.max(max,a,b);
      delta=Math.max(delta,Math.abs(b-a));
    }
  }
  const range=[min,max], span=[-delta,delta];
  current.tiles=[
    raster("reference",exact,range,sea,width,height),raster("result",computed,range,sea,width,height),
    raster("residual",err,span,balance,width,height)
  ];
  scale("refScale",range);
  scale("solScale",range);
  scale("errScale",span,true);
  set("mapCaption","Physical domain 0 ≤ x ≤ "+g.parameters.L+", 0 ≤ y ≤ 1. The first two panels share a colour range. Each error map rescales to the largest sampled absolute value at this time. Select a point to move the cross section.");
}
function cursor(x,y){
  if(!current.tiles) return;
  for(const [name,image] of current.tiles){
    const drawing=id(name),ctx=drawing.getContext("2d");
    ctx.drawImage(image,0,0);
    const w=drawing.width,h=drawing.height;
    ctx.beginPath();
    ctx.moveTo(0,(1-y)*h);
    ctx.lineTo(w,(1-y)*h);
    ctx.lineWidth=2.6;
    ctx.strokeStyle="rgba(255,255,255,0.87)";
    ctx.stroke();
    ctx.lineWidth=1.4;
    ctx.strokeStyle="#173546";
    ctx.setLineDash([6,5]);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.arc(w*x,(1-y)*h,5.25,0,2*Math.PI);
    ctx.fillStyle="#132f40";
    ctx.lineWidth=2.2;
    ctx.strokeStyle="#fff";
    ctx.fill();
    ctx.stroke();
  }
}
function curve(method,a,b,height,err) {
  const result=[];
  const point=(x,field)=>{
    const u=field??valueAt(method,x,height);
    result.push([x,err?u-analytic(x,height):u]);
  };
  if(current.g.benchmark==="transport" && method!=="ref"){
    const vector=current.fields[method][current.frame];
    for(let i=Math.floor(a*512);i<Math.ceil(b*512);i++){
      const left=Math.max(a,i/512),right=Math.min(b,(i+1)/512);
      point(left,vector[i]);
      if(err && id("zoom").checked){
        for(let k=1;k<8;k++) point(left+(right-left)*k/8,vector[i]);
      }
      point(right,vector[i]);
    }
  } else {
    const xs=Array.from({length:801},(_,i)=>a+(b-a)*i/800);
    if(method!=="ref"){
      // Include kinks on all vertical mesh edges and diagonal crossings.
      for(let j=0;j<=32;j++) {
        for(const x of [j/32,(j+(32*height)%1)/32]) if(a<x && x<b) xs.push(x);
      }
      xs.sort((x,y)=>x-y);
    }
    for(const x of xs) point(x,null);
  }
  return result;
}

function drawPlot(methods,x,y,err,zoom) {
  const canvas=id("plot"), width=canvas.clientWidth,height=canvas.clientHeight;
  const ratio=Math.max(1,Math.min(3,window.devicePixelRatio || 1));
  canvas.width=Math.round(width*ratio);
  canvas.height=Math.round(height*ratio);
  const c=canvas.getContext("2d");
  c.scale(ratio,ratio);
  const left=width<420?63:76,right=width-24,top=16,bottom=height-38;
  const len=current.g.parameters.L;
  const span=zoom ? (current.g.benchmark==="transport" ? 16/512 : 5/32) : 1;
  const start=clamp(x-span/2,0,1-span),stop=start+span;
  const list=["ref",...methods].map(m=>[m,curve(m,start,stop,y,err)]);
  const all=list.flatMap(([,pts])=>pts.map(pt=>pt[1]));
  let lo=Math.min(...all),hi=Math.max(...all);
  if(err) {
    hi=Math.max(Math.abs(lo),Math.abs(hi));
    lo=-hi;
  }
  const pad=hi-lo<1e-14 ? (err ? 1e-14 : 0.02) : (hi-lo)*0.07;
  lo-=pad;
  hi+=pad;
  const px=t=>left+(right-left)*(t-start)/span,py=u=>bottom-(bottom-top)*(u-lo)/(hi-lo);
  current.axis={start,span,left,right};
  c.font='12px "Ubuntu","Segoe UI",sans-serif';
  c.fillStyle="#445b69";
  c.textAlign="right";
  c.textBaseline="middle";
  c.lineWidth=1;
  for(let i=0;i<5;i++){
    const u=lo+(hi-lo)*i/4, v=py(u);
    c.strokeStyle="#dbe4e6";
    c.beginPath();c.moveTo(left,v);c.lineTo(right,v);c.stroke();
    c.fillText(Math.abs(u)<1e-15 ? "0" : (Math.abs(u)<.01 ? u.toExponential(1) : fmt(u,3)),left-9,v);
  }
  c.textAlign="center";
  const n=width<500?3:6;
  for(let i=0;i<=n;i++) {
    const t=start+span*i/n;
    c.fillText((len*t).toFixed(zoom ? 4 : 3),px(t),bottom+16);
  }
  c.textAlign="left";
  c.fillText("x",left-43,bottom+16);
  const ordered=[...list].sort(([a],[b])=>{
    const rank=m=>m==="ref"?2:m===current.method?1:0;
    return rank(a)-rank(b);
  });
  for(const [m,points] of ordered){
    c.globalAlpha=(m===current.method || m==="ref") ? 1 : .7;
    c.strokeStyle=tones[m];
    c.lineWidth=m==="ref"?1.5:m===current.method?2.45:1.55;
    c.setLineDash(m==="ref"?[6,5]:[]);
    c.beginPath();
    for(const [i,[t,u]] of points.entries()) {
      if(i) c.lineTo(px(t),py(u));
      else c.moveTo(px(t),py(u));
    }
    c.stroke();
  }
  c.globalAlpha=1;
  c.setLineDash([]);
  c.strokeStyle="#63808e";
  c.lineWidth=1;
  c.beginPath();c.moveTo(px(x),top);c.lineTo(px(x),bottom);c.stroke();
  for(const [m] of ordered){
    c.beginPath();
    const u=valueAt(m,x,y)-(err?analytic(x,y):0);
    c.arc(px(x),py(u),m===current.method ? 4.8 : 3.2,0,Math.PI*2);
    c.strokeStyle="#fff";c.lineWidth=1.5;c.fillStyle=tones[m];
    c.fill();c.stroke();
  }
  const legend=list.map(([m])=>{
    const el=node("span",m==="ref" && err ? "Zero" : labels[m]);
    el.style.setProperty("--mark",tones[m]);
    return el;
  });
  id("legend").replaceChildren(...legend);
}
function slice() {
  const {g,method}=current;
  const x=+id("x").value/2048, y=+id("y").value/1024;
  const err=id("showError").checked, zoom=id("zoom").checked;
  const ref=analytic(x,y),length=g.parameters.L,transport=g.benchmark==="transport";
  cursor(x,y);
  set("xValue","x = "+fmt(length*x));
  set("yValue","y = "+fmt(y));
  set("axisTitle",(transport?"Periodic cell averages":"Cross section at y = "+fmt(y))+(err?" · signed error":""));
  set("notice",transport ?
    "The 512 P0 cells are constant between faces. At a face the probe reads the cell on its right, except at L where it shows the left limit. Zoom in to inspect 16 cells. The analytic reference is continuous." :
    "The field is linear inside each triangle. Node values keep their original precision. The drawing maps verified reference coordinates to the ideal 32 × 32 grid within 1e−13. Move either slider to compare point values and signed errors.");
  const pairs=[["Analytic",fmt(ref,6),"Reference"]];
  for(const m of methods) {
    const u=valueAt(m,x,y);
    pairs.push([labels[m],fmt(u,6),u==null ? "Unavailable" : "Δ "+fmt(u-ref,6)]);
  }
  definitions(id("sample"),pairs);
  const shown=methods.filter(m=>current.fields[m].length && (m===method || id("all").checked));
  drawPlot(shown,x,y,err,zoom);
}
function chronology() {
  const {g}=current;
  const item=g.methods.hybrid;
  const steps=id("path");
  steps.replaceChildren();
  for(const s of item.steps){
    const row=node("li");
    row.append(node("strong",s.action),node("span",(s.step?"Step "+s.step+" · ":"")+s.reason));
    steps.append(row);
  }
  if(!item.steps.length) steps.append(node("li","No recorded policy action."));
  const work=g.benchmark==="transport" ? [["Partition attempts",item.partition_steps],["Proposal weight",fmt(item.shared_flux_weight)]] :
      [["Subsolves",item.subsolves],["Schwarz sweeps",item.sweeps]];
  definitions(id("facts"),[
    ["Direct",item.direct?"Yes":"No"],["Indicator",fmt(item.score,6)],["Cutoff",fmt(item.cutoff,6)],...work.map(([k,v])=>[k,v??"—"])
  ]);
  set("policy","Execution "+item.execution+" · Runtime check "+item.runtime+" · Independent accuracy "+item.validation+". "+
    (g.profile==="id" ? "Direct acceptance requires an admissible proposal, a passing indicator and internal checks. " :
    "This input is outside calibration support. A small indicator alone cannot trigger direct acceptance. ")+
    "The action history applies to the whole query. Transient indicators can describe a partial forecast before correction."+
    (g.benchmark==="transport" ? " Partition attempts include rejected steps. The proposal weight averages retained forecast coefficients over all steps, assigning zero to corrections and recoveries." : ""));
  const rows=data.events.filter(r=>r.family===g.benchmark);
  id("events").replaceChildren(...rows.map(r=>{
    const tr=node("tr");
    const title=r.method==="no_fallback" ? "Recovery disabled" : labels[r.intervention];
    for(const x of [r.unit,title,r.actions.join(" → ")||"—",r.execution,r.validation,r.issues.length ? "No" : "Yes"]) tr.append(node("td",x));
    return tr;
  }));
}
function snapshot() {
  const {g,frame,method}=current;
  buttons("routes",methods.map(m=>[m,null]),method,m=>{current.method=m;snapshot();});
  for(const button of id("routes").children){
    const m=button.dataset.value,item=g.methods[m];
    const label=node("h3");
    const dot=node("span","","dot");
    dot.style.setProperty("--mark",tones[m]);
    label.append(dot,node("span",labels[m]));
    const flag=item.validation;
    button.append(label,node("b",pct(item.relative[frame])),node("span",flag,"badge "+(flag==="PASS"?"":flag==="FAIL"?"fail":"unknown")),
      node("span","Primary "+pct(item.error)+" · "+secs(item.warm_median),"metrics"));
    button.setAttribute("aria-label",labels[m]+" at selected observation "+pct(item.relative[frame])+", primary "+pct(item.error)+", "+flag);
  }
  set("metric","Large value · relative L² error at this time. Badge · primary accuracy. Time · median of warm queries.");
  set("target","Target ≤ "+pct(g.methods.hybrid.limit)+(g.benchmark==="poisson" ? " · steady" : " · worst positive time"));
  maps();
  slice();
}
function render() {
  const g=current.g,p=g.parameters;
  const formula=node("strong",models[g.benchmark]);
  const keys=g.benchmark==="transport"?["c","L","A","beta","gamma","phase"]:["kappa","L","A","beta","b"];
  const greek={beta:"β",kappa:"κ",gamma:"γ",phase:"φ"};
  id("equation").replaceChildren(formula,...keys.map(k=>{
    const span=node("span");
    span.append(node("b",(greek[k]||k)+" "),node("span",String(p[k])));
    return span;
  }));
  function clock(){
    buttons("times",g.times.map((time,i)=>[i,g.benchmark==="poisson"?"Steady":"t = "+time]),current.frame,
      i=>{current.frame=i;clock();snapshot();});
  }
  clock();
  chronology();
  snapshot();
  set("selection","Showing "+data.cases.length+" of "+data.groups+" physical groups. Each population includes the first group in each predeclared stratum and the largest measured neural and hybrid errors in the population. Ties use run order. Extreme examples were selected after scoring. Use the complete tables to compare populations. Displayed fields come from the first warm repeat.");
  set("origin","Case "+g.index+" · "+g.selection.join(" · ")+". The probe and colour maps display pointwise differences. Reported L² errors were integrated offline on the physical domain before rounding.");
  id("receipts").replaceChildren();
  for(const [key,value] of [
      ["Design",data.freeze_sha256],["Summary",data.summary_sha256],["Group",g.group_id],
      ...methods.map(m=>[labels[m]+" · unit "+g.methods[m].unit,g.methods[m].field_sha256??"No measured field"])]){
    const row=node("p");row.append(node("strong",key+" "),node("code",value));id("receipts").append(row);
  }
}
function selectGroup() {
  const g=data.cases.find(g=>g.group_id===id("group").value);
  current.g=g;
  current.fields=Object.fromEntries(methods.map(m=>[m,g.methods[m].frames.map(unpack)]));
  current.frame=g.times.length-1;
  render();
}
function population() {
  const groups=data.cases.filter(g=>g.benchmark===id("family").value && g.profile===id("profile").value);
  options("group",groups.map(g=>[g.group_id,"#"+g.index+" · "+g.selection.join("  /  ")]));
  selectGroup();
}
function family() {
  const profiles=unique(data.cases.filter(g=>g.benchmark===id("family").value).map(g=>g.profile));
  options("profile",profiles.map(p=>[p,labels[p]]));
  population();
}
for(const key of ["x","y"]) id(key).addEventListener("input",slice);
for(const key of ["zoom","showError","all"]) id(key).addEventListener("change",slice);
for(const key of ["reference","result","residual"]) id(key).addEventListener("click",event=>{
  const box=event.target.getBoundingClientRect();
  id("x").value=Math.round(2048*clamp((event.clientX-box.left)/box.width,0,1));
  id("y").value=Math.round(1024*clamp(1-(event.clientY-box.top)/box.height,0,1));
  slice();
});
id("plot").addEventListener("click",event=>{
  const box=event.target.getBoundingClientRect(),a=current.axis;
  id("x").value=Math.round(2048*(a.start+a.span*clamp((event.clientX-box.left-a.left)/(a.right-a.left),0,1)));
  slice();
});
id("family").addEventListener("change",family);
id("profile").addEventListener("change",population);
id("group").addEventListener("change",selectGroup);
options("family",unique(data.cases.map(g=>g.benchmark)).map(f=>[f,labels[f]]));
set("scope",data.scope==="pilot"?"Pilot layout only":"Private study");
family();
window.addEventListener("resize",slice);
