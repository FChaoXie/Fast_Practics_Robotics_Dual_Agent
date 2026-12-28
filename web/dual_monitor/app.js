"use strict";
const $ = id => document.getElementById(id);
const set = (id,text) => { $(id).textContent = text; };
const el = (tag,text="",cls="") => {
  const n = document.createElement(tag);
  n.className = cls;
  n.textContent = text;
  return n;
};
const btn = (label,action) => {
  const n = el("button",label);
  n.onclick = action;
  return n;
};
const last = a => a[a.length-1];
const pad = n => String(n).padStart(2,"0");
const duration = t => pad(Math.floor(t/60))+":"+pad(Math.floor(t%60));
const latency = ms => ms==null ? "" : ms<1 ? "<1 ms" : ms<1000 ? Math.round(ms)+" ms" : (ms/1000).toFixed(2)+" s";
const names = {main:"主视角",left_wrist:"左腕相机",right_wrist:"右腕相机"};
const labels = {start:"初始位置",scan:"观察臂换位",lift:"抬起",above:"目标上方",released:"释放后",interrupted:"中止"};
const roles = {observer:"观察臂",operator:"执行臂"};
const kind = {local_check:"本地检查",pause:"暂停",resume:"恢复",local_retry:"本地重试",replan:"重规划",retry_wait:"请求等待",retry_sent:"重试",preflight:"预检",stop:"锁停",call:"工具",motion:"运动",moving:"运动开始",snapshot:"快照",image:"图像",task:"任务",
  journal:"执行",error:"异常",reuse:"技能复用",result:"结果",end:"记录结束",warning:"提示"};
let run="", offset=0, events=[], shots=[], index=-1, mode="all", follow=true, returns=new Map();
let timer, active, currentPhoto="", liveArms=null;
const requestedRun=new URLSearchParams(location.search).get("run");
if(requestedRun && /^\d{8}-\d{6}-\d{6}-[0-9a-f]{8}$/.test(requestedRun)){
  $("runs").add(new Option(requestedRun,requestedRun,true,true));
}
function openDetail(title,sections,pic="") {
  set("dialogTitle",title);
  const box = $("body");
  box.replaceChildren();
  if (pic) {
    const img=el("img");
    img.src=pic;
    img.alt=title;
    box.append(img);
  }
  for(const [label,value] of sections){
    if(value==null || value==="") continue;
    box.append(el("small",label),el("pre",typeof value==="string"?value:JSON.stringify(value,null,2)));
  }
  $("detail").showModal();
  $("detail").scrollTop=0;
}
$("close").onclick=()=>$("detail").close();
function url(file){
  return "/api/frame?"+new URLSearchParams({run,name:file});
}
function selectShot(i,live=false){
  follow=live;
  index=Math.max(0,Math.min(i,shots.length-1));
  if(!shots.length) index=-1;
  const shot=shots[index], key=run+"/"+shot?.id;
  if(key!==currentPhoto){
    currentPhoto=key;
    $("cameras").replaceChildren();
    for(const [name,title] of Object.entries(names)){
      const view=shot?.views[name];
      const button=el("button","","cam");
      button.setAttribute("aria-label","放大"+title);
      const msg=el("span",view?.file?"加载中…":"暂无画面");
      button.append(msg);
      if(view?.file){
        const img=el("img");
        img.alt=title;
        img.onload=()=>{msg.hidden=true;button.classList.add("ready");};
        img.onerror=()=>{msg.textContent="图像不可用";img.hidden=true;};
        img.src=url(view.file);
        button.append(img);
        button.onclick=()=>openDetail(title+" · 第 "+(index+1)+" 组",
          [["采集信息",view]],img.src);
        button.append(el("small",view.shape.slice().reverse().join(" × ")));
      }
      button.append(el("label",title));
      $("cameras").append(button);
    }
  }
  const moving=last(events.filter(e=>e.kind==="moving"||e.kind==="motion"));
  const stale=moving && moving.id>(shot?.id||0);
  set("stale",!follow?"历史快照":stale?"移动后待采集":"");
  $("follow").classList.toggle("accent",follow);
  $("follow").setAttribute("aria-pressed",String(follow));
  $("prev").disabled=index<=0;
  $("next").disabled=index>=shots.length-1;
  $("seek").max=Math.max(0,shots.length-1);
  $("seek").value=Math.max(0,index);
  set("number",(index+1)+" / "+shots.length);
  set("stamp",shot?"+"+shot.t.toFixed(2)+" s":"未采集");
  const stamp=shot && Object.values(shot.views)[0]?.stamp;
  set("clock",stamp==null?"":"传感器时间 "+stamp.toFixed(3)+" s");
  set("shot",shot?[shotLabel(shot),shot.turn?"第 "+shot.turn+" 轮":"本地采集",shot.warning].filter(Boolean).join("  ·  "):"等待任务采集图像");
}
$("prev").onclick=()=>selectShot(index-1);
$("next").onclick=()=>selectShot(index+1);
$("seek").oninput=e=>selectShot(Number(e.target.value));
$("follow").onclick=()=>selectShot(shots.length-1,true);
function shotLabel(e){
  return labels[e.label]||(!e.label||/^[a-f0-9]{12}$/.test(e.label)?Object.keys(e.views).length+" 路相机":e.label);
}
function taskName(e){
  if(["pause","resume","local_check","local_retry","retry_wait","replan"].includes(e.kind))return e.message;
  if(e.kind==="retry_sent")return "重新发送本轮模型请求 · 第 "+e.attempt+" 次尝试";
  if(e.kind==="end")return e.status==="cancelled"?"操作员已取消":e.status==="failed"?"任务异常结束":"本次记录已结束";
  return e.kind==="snapshot"?"采集快照 · "+shotLabel(e):
    e.kind==="motion"||e.kind==="moving"?(roles[e.arm]||e.arm)+" / "+e.name:
    e.name||e.title||e.label||e.error||e.warning||e.status||kind[e.kind];
}
function details(e){
  const out=returns.get(e.id);
  if(e.kind==="snapshot"){selectShot(shots.indexOf(e));return;}
  openDetail(taskName(e),[
    ["所属轮次",e.turn?"第 "+e.turn+" 轮":"本地执行"],
    ["恢复反馈",e.feedback],["工具源码",e.args?.code],["调用参数",e.args],["输出",out?.result],
    ["错误",out?.error||e.error],["耗时",latency(out?.ms??e.ms)],
    ["事件",e],["返回记录",out]
  ],e.views?.main?.file?url(e.views.main.file):"");
}
function renderEvents(){
  const log=$("events"), list=document.createDocumentFragment();
  const buckets={tools:["call","reuse","journal","replan","local_check","local_retry","pause","resume"],motion:["motion","moving","preflight","stop"],images:["snapshot","image"]};
  let n=0;
  const byId=new Map(events.map(e=>[e.id,e]));
  for(let i=events.length-1;i>=0;i--){
    const e=events[i], out=returns.get(e.id);
    const bad=!!(e.error||out?.error||e.warning||e.status==="failed");
    if(!kind[e.kind] || (mode==="errors"?!bad&&!["replan","local_retry","pause"].includes(e.kind):mode!=="all"&&!buckets[mode].includes(e.kind))) continue;
    n++;
    const row=btn("",()=>details(e));
    row.className="row";
    let prefix="",parent=byId.get(e.parent);
    while(parent&&parent.id<e.id&&prefix.length<12){
      prefix+="↳ ";parent=byId.get(parent.parent);
    }
    const mark=bad?"异常":e.kind==="call"&&!out?"执行中":out?.hits?"命中缓存":e.turn?"R"+e.turn:"本地";
    row.append(el("time","+"+e.t.toFixed(2)+"s"),el("span",kind[e.kind],"tag"),
      el("b",prefix+taskName(e)),el("small",mark,bad?"bad":"ok"),
      el("span",latency(out?.ms??e.ms),"ms"),el("span","›","arrow"));
    list.append(row);
  }
  if(!n) list.append(el("div","暂无符合条件的记录","empty"));
  log.replaceChildren(list);
}
$("filters").onclick=e=>{
  if(!e.target.dataset.mode) return;
  mode=e.target.dataset.mode;
  for(const b of $("filters").children)b.classList.toggle("selected",b===e.target);
  $("events").scrollTop=0;
  renderEvents();
};
function renderRounds(requests,replies){
  const box=$("rounds"), list=document.createDocumentFragment();
  set("model",last(requests)?.model||"R / PLANNER");
  const calls=events.filter(e=>e.kind==="call");
  if(!requests.length){
    list.append(el("div",events.length?"本次尚无模型请求\n本地执行记录可在左侧查看":"等待模型请求","empty"));
  }
  for(const r of requests.slice().reverse()){
    const reply=replies.get(r.turn), result=reply?.result;
    const card=el("article","","card"),head=el("div","","line");
    const retry=events.filter(e=>e.turn===r.turn&&["retry_wait","retry_sent"].includes(e.kind));
    const waiting=last(retry)?.kind==="retry_wait";
    const state=reply?.error?"失败":reply?"已回复":last(events)?.kind==="end"?"未返回":waiting?"等待重试":"等待响应";
    head.append(el("b","第 "+r.turn+" 轮"),el("small",state,reply?.error?"bad":"ok"),el("span",latency(reply?.ms),"ms"));
    card.append(head);
    const recovery=events.find(e=>e.kind==="replan"&&e.turn===r.turn);
    if(recovery)card.append(el("p",recovery.message));
    if(retry.length){
      card.append(el("small","本轮 HTTP 尝试 "+(1+retry.filter(e=>e.kind==="retry_sent").length)+" 次"));
      if(waiting&&!reply)card.append(el("p",last(retry).message));
    }
    const outline=events.find(e=>e.kind==="global_plan"&&e.turn===r.turn);
    if(Array.isArray(outline?.steps)){
      const plan=el("ol","","global-plan");
      for(const step of outline.steps)plan.append(el("li",step));
      card.append(el("small","全局任务步骤"),plan);
    }
    const d=result?.decision;
    if(d && typeof d==="object"){
      const fields={goal:"当前目标",observation:"已有观察",uncertainty:"待确认",reason:"选择依据",strategy:"选择策略",expected_result:"预期结果"};
      const dl=el("dl");
      for(const [key,label] of Object.entries(fields)){
        if(typeof d[key]==="string"&&d[key])dl.append(el("dt",label),el("dd",d[key]));
      }
      card.append(dl);
    }else if(r.goal)card.append(el("small","本轮目标"),el("p",r.goal));
    const sequence=[];
    for(const item of Array.isArray(result?.steps)?result.steps:[]){
      const name=item?.tool||String(item);
      if(last(sequence)?.name===name)last(sequence).n++;
      else sequence.push({name,n:1});
    }
    const steps=sequence.map(s=>s.name+(s.n>1?" × "+s.n:"")).join(" → ");
    const summary=reply?.error||result?.answer||result?.reason||result?.choice||result?.action||result?.recipe||steps;
    if(reply){
      const action=typeof summary==="string"?summary:JSON.stringify(summary);
      const p=el("p",action||JSON.stringify(result)?.slice(0,220));
      p.className="summary";
      card.append(el("small","模型回复 / 计划"),p);
    }
    const linked=shots.filter(s=>s.turn===r.turn&&s.batch===r.batch);
    const used=calls.filter(c=>c.turn===r.turn&&c.batch===r.batch);
    const outcome=last(used.map(c=>returns.get(c.id)).filter(x=>x?.error));
    if(outcome)card.append(el("p","执行反馈 · "+outcome.error,"bad"));
    else if(used.length)card.append(el("small","执行反馈 · 已返回 "+used.filter(c=>returns.has(c.id)).length+" / "+used.length));
    const seen=r.images.map(ref=>last(events.filter(e=>e.kind==="image"&&e.id<r.id&&e.ref===ref))).filter(Boolean);
    const counts=[used.length+" 次工具调用",linked.length+" 组新快照",r.images.length+" 张模型输入"];
    if(reply?.estimate>=r.turn) counts.push("预计 "+reply.estimate+" 轮");
    card.append(el("small",counts.join(" · ")));
    card.append(btn("决策详情",()=>openDetail("第 "+r.turn+" 轮",[
      ["任务",r.goal],["反馈",r.feedback],["模型输入图像 ID",r.images],["公开回复",result],
      ["错误",reply?.error],["请求耗时",latency(reply?.ms)],
      ["本轮工具与结果",used.map(c=>({tool:c.name,args:c.args,result:returns.get(c.id)?.result,error:returns.get(c.id)?.error}))]
    ])));
    for(const shot of linked){
      const i=shots.indexOf(shot);
      card.append(btn("快照 "+(i+1),()=>selectShot(i)));
    }
    seen.forEach((e,i)=>card.append(btn("输入图 "+(i+1),()=>details(e))));
    list.append(card);
  }
  box.replaceChildren(list);
}
function renderArms(){
  const initial=events.find(e=>e.kind==="arms");
  const sample=last(events.filter(e=>e.kind==="arm_sample"))||initial;
  const moves=events.filter(e=>["motion","moving","preflight"].includes(e.kind));
  $("armPanel").hidden=!initial&&!moves.length;
  const area=$("arms");
  area.replaceChildren();
  for(const [name,label] of Object.entries(roles)){
    const history=moves.filter(e=>e.arm===name);
    const receipt=last(history.filter(e=>e.q && e.id>(sample?.id||0)));
    const s=liveArms?liveArms.states?.[name]:receipt||sample?.states?.[name];
    const event=last(history),check=liveArms?liveArms.checks?.[name]:last(history.filter(e=>e.kind==="preflight"));
    const stop=last(events.filter(e=>e.kind==="stop"));
    const state=liveArms?(s?"现场采样":"反馈中断"):
      stop?.confirmed===false?"锁定 · 停止未确认":stop?"锁停":event?.error?"异常":
      event?.kind==="moving"?"运动中":event?.kind==="motion"?"已返回":"状态采样";
    const panel=el("div","","arm"), row=el("div","","line");
    row.append(el("b",label+" · "+name),el("small",state,event?.error||stop?.confirmed===false?"bad":"ok"));
    panel.append(row);
    if(s){
      if(s.status){
        const {enabled,ctrl_mode:ctrl,mode_feedback:mode,error_code:code}=s.status;
        const control=({0:"待机",1:"CAN",2:"示教"})[ctrl]??("控制模式 "+ctrl);
        const motion=({0:"MOVE_P",1:"MOVE_J",2:"MOVE_L",3:"MOVE_C"})[mode]??("模式 "+mode);
        panel.append(el("div",[control,ctrl===1?motion:"",enabled?"已使能":"未使能","故障码 "+code].filter(Boolean).join(" · "),code?"bad":""));
      }
      const mm=x=>(x*1000).toFixed(2);
      if(s.base_T_tcp)panel.append(el("div","TCP   "+s.base_T_tcp.slice(0,3).map(x=>mm(x[3])).join("   ")+" mm"));
      if(s.base_T_end)panel.append(el("div","末端  "+s.base_T_end.slice(0,3).map(x=>mm(x[3])).join("   ")+" mm"));
      panel.append(el("div",s.width==null?"夹爪开度不可用":"夹爪  "+mm(s.width)+" mm"),
        el("div","J1–"+s.q.length+"  "+s.q.map(x=>(x*180/Math.PI).toFixed(1)+"°").join("  ")));
      if(s.gripper?.torque_nm!=null)panel.append(el("div","夹爪扭矩  "+s.gripper.torque_nm.toFixed(3)+" N·m"));
    }
    if(check){
      const blocked=check.error||["blocked","rejected"].includes(check.status);
      const reason=check.error||check.blockers?.join(", ")||check.status;
      const p=el("small",(liveArms?"监控进程 · 当前姿态预检 · ":"")+(check.name||check.action||"move_j")+" · "+(blocked?"预检拒绝  "+reason:"预检通过  "+check.samples+" 个采样点"),blocked?"bad":"ok");
      panel.append(p);
    }
    area.append(panel);
  }
}
function render(){
  const start=events[0], tail=last(events);
  const requests=events.filter(e=>e.kind==="request");
  const replies=new Map(events.filter(e=>e.kind==="reply").map(e=>[e.turn,e]));
  returns=new Map(events.filter(e=>e.kind==="return").map(e=>[e.parent,e]));
  shots=events.filter(e=>e.kind==="snapshot");
  const status=tail?.kind==="end"?(tail.status==="cancelled"?"已取消":tail.status==="failed"?"执行异常":"已结束"):
    tail?.kind==="pause"?(tail.locked?"保护锁定":"等待人工建议"):tail?.kind==="resume"?"核对状态":
    tail?.kind==="retry_wait"?"等待重试":tail?.kind==="retry_sent"?"正在重试":
    tail?.kind==="done"?"等待下一任务":tail?.kind==="request"?"模型推理中":start?"记录中":"等待任务";
  const initial=events.find(e=>e.kind==="arms");
  const device=initial?.workcell;
  const hardware=["hardware_feedback","guarded_hardware"].includes(device?.backend);
  const access=device?.motion_tools?.length?"运动已授权":device?.backend==="guarded_hardware"?"仅预检":"只读";
  const task=hardware&&!liveArms;
  set("state",liveArms?(liveArms.error?"反馈中断":"独立只读监控"):
    task && tail?.kind!=="end" ? access+" · "+status : status);
  $("state").className="pill "+(tail?.kind==="end"?"":"live");
  set("title",start?.title||"等待任务");
  set("date",liveArms?.at?"采样时间 "+liveArms.at.replace("T"," "):start?.started?.replace("T"," ")||"EXECUTION MONITOR");
  set("time",tail?.t>0 && tail.t<60 ? tail.t.toFixed(2)+" s" : duration(tail?.t||0));
  set("turns",requests.length+(task&&initial.max_requests?" / "+initial.max_requests:""));
  const calls=events.filter(e=>e.kind==="call"||!e.parent&&["motion","snapshot"].includes(e.kind)).length;
  set("calls",calls+(task&&initial.max_calls?" / "+initial.max_calls:""));
  set("wait",replies.size?latency([...replies.values()].reduce((a,b)=>a+b.ms,0)):"0 s");
  const warning=liveArms?.error?liveArms:tail?.kind==="pause"?{warning:tail.message}:last(events.filter(e=>e.skipped||e.warning||e.kind==="error"));
  $("notice").hidden=!warning;
  set("notice",warning?.warning||warning?.error||(warning?"部分记录缺失":""));
  set("foot",run?"页面仅供查看 · "+run:"本机只读监控");
  selectShot(follow?shots.length-1:index,follow);
  renderArms();
  renderRounds(requests,replies);
  renderEvents();
}
async function poll(){
  clearTimeout(timer);
  active?.abort();
  const controller=active=new AbortController();
  const deadline=setTimeout(()=>controller.abort(),4500);
  let delay=1200;
  try{
    const selected=$("runs").value;
    const query=new URLSearchParams({run:selected||run,offset:!selected||selected===run?offset:0});
    const res=await fetch("/api/state?"+query,{signal:controller.signal});
    if(res.status===404&&selected){set("state","找不到该任务");$("state").className="pill bad";return;}
    if(res.status===404&&run){run="";offset=0;delay=0;return;}
    if(!res.ok)throw Error();
    const data=await res.json();
    if(controller!==active)return;
    if($("runs").dataset.list!==data.runs.join()){
      $("runs").dataset.list=data.runs.join();
      $("runs").replaceChildren(new Option("跟随最新任务",""),...data.runs.map(n=>new Option(n.slice(0,15)+" · "+n.slice(-5),n)));
      $("runs").value=selected;
    }
    if(!selected&&data.runs.length&&data.run!==data.runs[0]){run="";offset=0;delay=0;return;}
    const changed=data.run!==run||data.reset||!offset;
    if(changed){events=[];if(data.run!==run){follow=true;index=-1;}}
    run=data.run;
    offset=data.offset;
    events.push(...data.events);
    const newFeedback=liveArms?.at!==data.live?.at||liveArms?.error!==data.live?.error;
    liveArms=data.live||null;
    if(changed||newFeedback||data.events.length||$("state").textContent==="连接中断")render();
    delay=data.more?0:data.refresh;
  }catch(err){
    if(controller===active){set("state","连接中断");$("state").className="pill bad";}
  }finally{
    clearTimeout(deadline);
    if(controller===active)timer=setTimeout(poll,delay);
  }
}
$("runs").onchange=()=>{
  const selected=$("runs").value;
  history.replaceState(null,"",location.pathname+(selected?"?run="+encodeURIComponent(selected):""));
  poll();
};
render();
poll();
