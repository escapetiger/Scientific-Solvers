(() => {
  const get = name=>document.getElementById(name);
  const check=(value,why)=>{if(!value)throw new Error(why)};
  const select=(key,value)=>{
    const target=get(key);
    target.value=value;
    target.dispatchEvent(new Event("change"));
    check(target.value===value,"option is missing "+key);
  };
  const button=(key,value)=>{
    const result=get(key).querySelector('button[data-value="'+value+'"]');
    check(result,"missing control "+key);
    result.click();
    check(get(key).querySelector('button[data-value="'+value+'"]').ariaPressed==="true","focus state "+key);
  };
  const info=JSON.parse(get("data").textContent);
  const cases=info.cases.filter(c=>c.benchmark===FIELD_FAMILY);
  let observations=0,probes=0,maxDelta=0,unavailable=0;
  const difference=(a,b)=>{
    const gap=Math.abs(a-b);
    check(Number.isFinite(gap) && gap<1e-12,"interior probe difference "+gap);
    maxDelta=Math.max(maxDelta,gap);
    probes++;
  };
  select("family",FIELD_FAMILY);
  for(const sample of cases){
    if(sample.profile!==get("profile").value)select("profile",sample.profile);
    if(sample.group_id!==get("group").value)select("group",sample.group_id);
    check(current.g.group_id===sample.group_id && get("receipts").textContent.includes(sample.group_id),"unexpected group");
    check(get("events").rows.length===info.events.filter(e=>e.family===sample.benchmark).length,"events missing");
    check(get("path").children.length===Math.max(sample.methods.hybrid.steps.length,1),"incorrect trace");
    check(get("routes").children.length===4 && get("times").children.length===sample.times.length,"missing selectors");
    for(let i=0;i<sample.times.length;i++){
      button("times",i);
      for(const [j,[x,y]] of info.probes.entries()) difference(analytic(x,y),sample.references[i][j]);
      for(const m of info.order){
        button("routes",m);
        const row=sample.methods[m],control=get("routes").querySelector('[aria-pressed="true"]');
        check(control.querySelector(".badge").innerText===row.validation,"wrong validation");
        check(current.method===m && current.frame===i && get("sample").children.length===5,"stale time or probe");
        if(!row.frames.length){
          check(!get("missing").hidden && get("maps").hidden,"unavailable field");
          unavailable++;
          continue;
        }
        check(Math.abs(parseFloat(control.querySelector("b").innerText)-100*row.relative[i])<0.000501,"checkpoint error");
        check(get("maps").hidden===(sample.benchmark==="transport"),"wrong representation");
        for(const [j,[x,y]] of info.probes.entries()) difference(valueAt(m,x,y),row.checks[i][j]);
        check(get("maps").hidden || get("result").getContext("2d").getImageData(21,25,1,1).data[3]===255,"blank field");
        check(!/NaN|undefined|Infinity/.test(document.body.innerText),"invalid display");
        check(document.documentElement.scrollWidth<=innerWidth+1,"horizontal overflow");
        observations++;
      }
    }
  }
  for(const key of ["showError","zoom","all"])get(key).click();
  for(const x of [0,799,2048]){
    get("x").value=x;
    get("x").dispatchEvent(new Event("input"));
    check(current.axis.span<1 && get("sample").innerText.length>15,"zoom or point readout");
    difference(valueAt("ref",x/2048,0.5),analytic(x/2048,0.5));
  }
  if(FIELD_FAMILY!=="transport"){
    const image=get("result");
    if(!get("maps").hidden){
      const bounds=image.getBoundingClientRect();
      image.dispatchEvent(new MouseEvent("click",{clientX:bounds.x+.62*bounds.width,clientY:bounds.y+.38*bounds.height}));
      check(Math.abs(+get("x").value/2048-.62)<.012 && Math.abs(+get("y").value/1024-.62)<.012,"map-point mismatch");
    }
  }
  for(const detail of document.querySelectorAll("details")){
    detail.open=true;
    check(document.documentElement.scrollWidth<=innerWidth+1,"detail overflow");
    detail.open=false;
  }
  for(const key of ["showError","zoom","all"])get(key).click();
  get("x").value=800;
  get("y").value=448;
  select("profile",FIELD_FAMILY==="transport"?"ood_parameter":"id");
  button("routes",FIELD_FAMILY==="transport"?"neural":"hybrid");
  if(FIELD_FAMILY==="transport")get("showError").click();
  return {cases:cases.length,observations,unavailable,probes,maxDelta,width:innerWidth,height:document.documentElement.scrollHeight};
})()
