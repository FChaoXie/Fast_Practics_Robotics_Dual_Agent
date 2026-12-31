'use strict';
const by = id => document.getElementById(id);
const text = (id, value) => { by(id).textContent = value == null ? '—' : value; };
const show = (id, yes) => { by(id).hidden = !yes; };
function el(tag, cls, value) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (value !== undefined) n.textContent = value;
  return n;
}
const names = {fixed:'Fixed camera', left_wrist:'Left wrist', rear_wrist:'Rear wrist', left:'Left arm', rear:'Rear arm'};
const statuses = {RUNNING:'Running', WAITING_INPUT:'Awaiting input', PAUSED:'Paused', CANCELLED:'Cancelled',
  RECONCILE:'Reconciliation pending', REVIEW:'Review pending', SAFETY_HOLD:'Workcell locked', SUCCEEDED:'Succeeded', FAILED:'Failed',
  RETURNED:'Returned', RECOVERING:'Recovering', IN_FLIGHT:'Awaiting feedback', COMPLETED:'Action completed', PENDING:'Pending',
  NOT_SENT:'Not sent', UNKNOWN:'Unknown receipt'};
const labels = {start:'Start',tool:'Tool',plan:'Plan',failure:'Issue',control:'Control',advice:'Operator',
  reasoning_request:'R request',reasoning_estimate:'Estimate',probe_selected:'Probe',probe_revision:'Revision',
  model_assessment:'R review',verification:'Verification',result:'Status',verification_generated:'Criteria',
  human_request:'Help request',recovery:'Recovery',recovery_state:'Recovery',completion_criteria:'Goal',
  sam3_search:'Search',sam3_review:'SAM3 archive',sam3_review_error:'Archive error',
  search_recovery:'Region review',tool_request:'Tool request',
  stationary_feedback:'Stability',inter_arm_recheck:'Arm check',
  quality_gate:'Quality',budget_exhausted:'Budget',extend:'Extension',motion_check:'Motion check'};
const conditions = {live:'Connected', stale:'Stale feedback', idle:'Awaiting task', error:'Read error'};
const cameraStates = {starting:'Connecting',error:'Connection error',stale:'Stale frame',closed:'Closed',off:'Preview off',unsupported:'No separate preview'};
const paces = {plan:'On track',reuse:'Reuse valid observations',act:'Proceed with actions',unblock:'Resolve blockers',finish:'Finish and verify',unlimited:'Follow observed evidence'};
const stateClass = s => ['SUCCEEDED','COMPLETED','RUNNING','RETURNED'].includes(s) ? 'ok' :
  ['FAILED','UNKNOWN','SAFETY_HOLD'].includes(s) ? 'bad' : 'warn';
const fmtTime = t => new Date(t).toLocaleTimeString('en-GB',{hour12:false});
const finalStates = ['SUCCEEDED','CANCELLED','FAILED','RETURNED'];
let data = null, selected = '', view = 'steps', filter = 'events', connected = false;
let busy = false, stopping = false, activePrompt = '', pollTimer, noticeTimer, dialogRequest, serial = 0;
let lastJob = '', zoomId = '';
const cards = new Map();
function notice(message) {
  text('notice', message); show('notice', true); clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => show('notice', false), 3800);
}
function details(label, payload) {
  const node = el('details');
  node.append(el('summary','', label), el('pre','', JSON.stringify(payload, null, 2)));
  return node;
}
function badge(id, message, cls) { text(id, message); by(id).className = 'tag ' + cls; }

function blankFeed(card, reason) {
  card.img.hidden = true;
  card.empty.hidden = false;
  card.empty.querySelector('span').textContent = reason;
  card.node.classList.remove('live');
  if (card.id === zoomId) {
    by('zoom').querySelector('img').hidden = true;
    by('zoom').querySelector('p').textContent = reason;
  }
}
function zoom(card) {
  const d = by('zoom');
  zoomId = card.id;
  d.querySelector('b').textContent = names[card.id] || card.id;
  d.querySelector('p').textContent = card.img.hidden ? card.node.title : '';
  d.querySelector('img').hidden = card.img.hidden;
  if (!card.img.hidden) d.querySelector('img').src = card.img.src;
  d.showModal();
}
function createFeed(id) {
  const node = by('cam-template').content.firstElementChild.cloneNode(true);
  const card = {id, node, img:node.querySelector('img'), empty:node.querySelector('.cam-empty'), url:'', loading:false};
  node.querySelector('b').textContent = names[id] || id;
  node.onclick = () => zoom(card);
  cards.set(id, card); by('feeds').append(node);
  return card;
}
async function refreshFeed(card) {
  if (card.loading || !card.live || !connected || document.hidden || stopping) return;
  card.loading = true;
  try {
    const response = await fetch('/camera/' + encodeURIComponent(card.id), {signal:AbortSignal.timeout(1600)});
    if (response.status !== 200) throw Error('Waiting for next frame');
    const blob = await response.blob();
    if (!card.live || !connected || stopping) return;
    const old = card.url;
    card.url = URL.createObjectURL(blob);
    card.img.src = card.url; card.img.hidden = false; card.empty.hidden = true;
    card.node.classList.add('live');
    if (card.id === zoomId) {
      const d = by('zoom');
      d.querySelector('img').hidden = false; d.querySelector('img').src = card.url;
      d.querySelector('p').textContent = '';
    }
    if (old) URL.revokeObjectURL(old);
  } catch (_) {
    blankFeed(card, 'Reconnecting');
  } finally {
    card.loading = false;
  }
}
function cameras(cams) {
  for (const [key, card] of cards) {
    if (!cams.some(c => c.id === key)) {
      card.live = false; card.node.remove(); cards.delete(key);
      if (card.url) URL.revokeObjectURL(card.url);
    }
  }
  by('feeds').classList.toggle('single', cams.length === 1);
  text('cam-count', cams.filter(c => c.state === 'live').length + ' / ' + cams.length + ' online');
  for (const c of cams) {
    const card = cards.get(c.id) || createFeed(c.id);
    card.node.title = c.error || ((names[c.id] || c.id) + ' · Click to enlarge');
    card.node.classList.toggle('error', c.state === 'error');
    card.node.querySelector('small').textContent = c.state === 'live' ? c.width + ' × ' + c.height : c.id;
    card.live = c.state === 'live';
    if (!card.live) blankFeed(card, cameraStates[c.state] || 'Waiting for video');
    else if (card.img.hidden) refreshFeed(card);
  }
}
function arms(rows) {
  const host = by('arms');
  const opened = new Set([...host.querySelectorAll('details[open]')].map(d => d.dataset.id));
  host.replaceChildren();
  for (const a of rows) {
    const box = el('div','arm'), head = el('div','row'), grid = el('div','arm-data');
    head.append(el('b','',names[a.id] || a.id),el('span','small mono',a.id),el('span','spacer'),
      el('span','led '+a.state,conditions[a.state]));
    const vals = [...(a.xyz || [null,null,null]),a.width,a.effort];
    ['X','Y','Z','Gap (mm)','Torque (N·m)'].forEach((label,i) => {
      const n = el('div');
      n.append(el('div','small',label), el('div','value',Number.isFinite(vals[i]) ? vals[i].toFixed(i===4?3:2) : '—'));
      grid.append(n);
    });
    box.append(head,grid);
    if (a.joints) {
      const info = el('details'); info.dataset.id = a.id; info.open = opened.has(a.id);
      info.append(el('summary','','Joint angles'),el('div','mono',a.joints.map((v,i) => 'J'+(i+1)+' '+v+'°').join('   ')));
      box.append(info);
    }
    host.append(box);
  }
  if (!rows.length) host.append(el('div','empty','No arms at this workcell'));
}
function updateJobs(d) {
  const jobs = d.jobs;
  const key = JSON.stringify([jobs,d.active_id,selected]);
  if (key === by('history').dataset.key) return;
  const select = by('history'); select.dataset.key = key;
  select.replaceChildren(new Option(d.active_id ? 'Current task' : 'Latest task',''));
  for (const j of jobs) {
    if (j.id !== d.active_id) select.add(new Option(j.id.slice(0,7) + ' · ' + j.goal, j.id));
  }
  select.value = selected; select.disabled = select.options.length === 1;
}
function taskInfo(d) {
  const j = d.task;
  const isHistory = Boolean(j && d.active_id && d.active_id !== j.id);
  if (!j) {
    badge('status', d.mode === 'preview' ? 'Standalone preview' : 'Waiting for task','');
    text('goal', d.mode === 'preview' ? 'Local camera preview' : 'No task history for this workcell');
  } else {
    badge('status', statuses[j.status] || j.status, stateClass(j.status)); text('goal',j.goal);
  }
  text('mode', isHistory ? 'Past task' : d.mode === 'task' ? 'Task monitor' : d.mode === 'preview' ? 'Preview · Read-only history' : 'Read-only task history');
  text('job-id',j ? j.id.slice(0,12) : ''); by('job-id').title = j ? j.id : '';
  show('more', by('goal').classList.contains('open') || by('goal').scrollHeight > by('goal').clientHeight + 1);
  const warnings = [];
  if (d.locked) warnings.push('Workcell locked. Check the task terminal.');
  if (d.outstanding) warnings.push('Pending action receipts at this workcell · '+d.outstanding);
  if (isHistory) warnings.push('Camera and arm panels show the live workcell, even when you view a past task.');
  if (j && d.controls && j.signal && j.status !== 'PAUSED') warnings.push(j.signal==='pause'?'Pause requested.':'Cancellation requested.');
  if (d.finished) warnings.push('Monitoring has ended. The last task record remains visible.');
  text('warning',warnings.join(' ')); show('warning',warnings.length);
}
function controls(d) {
  const j = d.task, on = Boolean(j && d.controls && !finalStates.includes(j.status));
  const paused = on && j.status === 'PAUSED';
  show('pause', on && !paused); show('resume', paused); show('cancel', on);
  by('pause').disabled = !connected || busy || !on || Boolean(j.signal);
  by('resume').disabled = !connected || busy || !d.resumable || d.locked || d.outstanding>0;
  by('cancel').disabled = !connected || busy || !on || j.signal==='cancel';
  const waiting = on && j.status==='WAITING_INPUT' && Boolean(j.question);
  show('operator', waiting);
  if (waiting) {
    if (j.question !== activePrompt) { by('advice').value=''; activePrompt = j.question; }
    text('question', j.reason);
    const blocked = !connected || busy || j.advice_pending || Boolean(j.signal);
    by('reply').querySelectorAll('button,textarea').forEach(n => {
      n.disabled = blocked || (j.human_budget_blocked && n.id !== 'extend');
    });
  }
}
function progress(j) {
  const counts = j && j.budgets;
  text('revision', j ? 'Plan v'+j.version : '');
  text('stepNo', j ? 'Completed '+j.position+' / '+j.steps.length : '');
  const step = j && j.steps[j.position];
  const title = !j ? 'No active task' : finalStates.includes(j.status) ? statuses[j.status] :
    j.planning === 'model' ? 'R is planning or reviewing' : step ? step.name : 'Awaiting plan or verification';
  text('current',title);
  const reason = j && j.status !== 'RUNNING' ? j.reason : j && j.probe_guidance ? j.probe_guidance.instruction : '';
  text('taskNote',reason || '');
  const box = by('metrics'); box.replaceChildren();
  for (const [key,label] of [['rounds','Main rounds'],['requests','Model requests'],['calls','Tool calls'],['human','Operator requests']]) {
    const row = el('div','row'), metric = el('div','metric');
    const item = key==='rounds' && j && counts && !counts.rounds
      ? {used:j.main_rounds ?? counts.requests.used, limit:j.rounds_limit} : counts && counts[key];
    const labelNode = el('span','',label);
    if (key==='rounds' && j && j.expected_rounds) {
      const rounds = j.expected_rounds;
      labelNode.append(el('em','',' · '+rounds+(rounds===1?' round':' rounds')+' planned'));
    }
    const nums = el('b','mono', item ? item.used+' / '+(item.limit == null ? '∞' : item.limit) : '—');
    row.append(labelNode,nums);
    const bar = el('progress');
    bar.setAttribute('aria-label', label + ' used');
    bar.max = item && item.limit ? item.limit : 1;
    bar.value = item && item.limit ? item.used : 0;
    metric.append(row,bar); box.append(metric);
  }
  const hasReminder = Boolean(j && j.budgets.requests.used);
  show('reminder',hasReminder);
  if (hasReminder) {
    by('reminder').classList.toggle('strict',j.severity==='strict');
    text('severity',j.severity.toUpperCase());
    text('pace', (j.remaining_percent == null ? '' : j.remaining_percent+'% left including this round · ') + paces[j.pace]);
    text('instruction',j.reminder); by('instruction').parentElement.hidden=!j.reminder;
  }
}
function listContent(host, key, render) {
  if (host._key === key) return;
  const scroll = host.scrollTop;
  const opened = new Set([...host.querySelectorAll('details[open]')].map(n => n.dataset.id));
  host._key = key;
  host.replaceChildren();
  render();
  host.querySelectorAll('details').forEach(n => n.open = opened.has(n.dataset.id));
  host.scrollTop = scroll;
}
function plan(j) {
  const box = by('steps');
  const list = j ? j[view] : [];
  const key = JSON.stringify([view,list,j && j.position,j && j.status,j && j.pending]);
  listContent(box,key,() => {
    if (!list.length) box.append(el('div','empty',j ? 'No records to show' : 'Waiting for task to start'));
    list.forEach((item,i) => {
      const step = view === 'steps';
      const achieved = step ? i < j.position : view==='criteria' && !j.pending.includes(item);
      const current = step && i===j.position && !finalStates.includes(j.status);
      const row = el('div','step'+(achieved?' done':current?' current':''));
      const content = el('div');
      row.append(el('span','index',achieved?'✓':String(i+1).padStart(2,'0')),content);
      if (step) {
        content.append(el('div','step-name',item.name));
        if (item.args && Object.keys(item.args).length) {
          const info = details('Arguments', item.args); info.className='small'; info.dataset.id='s'+i; content.append(info);
        }
        if (current) row.append(el('span','tag ok','Current'));
      } else content.textContent = item;
      box.append(row);
    });
    if (view==='outline' && j && j.reference.length && JSON.stringify(j.reference)!==JSON.stringify(j.outline)) {
      const initial = details('Initial outline',j.reference); initial.dataset.id='initial'; box.append(initial);
    }
  });
}
const issue = e => e.error || (e.gaps && e.gaps.length) || ['failure','recovery','recovery_state','budget_exhausted','assessment_rejected'].includes(e.kind);
const candidateCount = n => n === 1 ? '1 candidate' : n + ' candidates';
function events(j) {
  const box = by('events');
  let entries = !j ? [] : filter === 'actions' ? j.actions : j.events;
  if (filter==='tools') entries = entries.filter(e=>e.kind==='tool');
  if (filter==='issues') entries = entries.filter(issue);
  const key = JSON.stringify([filter,entries.map(e=>e.seq || [e.id,e.state])]);
  listContent(box,key,() => {
    if (!entries.length) box.append(el('div','empty',j ? 'No records to show' : 'Waiting for task events'));
    for (const e of entries) {
      const item = details('', e), row = item.querySelector('summary'), act = filter==='actions';
      item.className='event'; item.dataset.id=String(e.seq||e.id);
      const label = act ? (statuses[e.state]||e.state) : (labels[e.kind]||e.kind);
      const title = act ? e.intent.device+' · '+e.intent.operation :
        e.kind==='advice' ? (e.matched ? 'Received · ' : 'Unmatched · ')+e.text :
        e.kind==='tool_request' ? [e.effect, 'Tried '+e.tried.join(', ')].join(' · ') :
        e.kind==='search_recovery' ? [e.target_id || (typeof e.target === 'string' ? e.target : e.tool), e.fallback, e.regions?candidateCount(e.regions.candidates.length):e.fallback_skipped||e.fallback_error].join(' · ') :
        e.kind==='sam3_search' ? [e.box_xyxy?'Box prompt':e.advice_id?'Operator hint':'Standard search', names[e.camera]||e.camera,
          e.prompt, e.roi_xyxy ? '['+e.roi_xyxy.join(', ')+']' : 'Full frame',
          e.gaps?.length ? e.gaps.join(', ') : e.selected_index==null ? 'None selected' : 'Candidate #'+e.selected_index].join(' · ') :
        e.kind==='sam3_review' ? [e.prompt, e.purpose==='proposal'?'Crop proposal only':candidateCount(e.instances)].join(' · ') :
        e.kind==='stationary_feedback' ? [names[e.arm]||e.arm, e.phase==='before'?'Before capture':'After capture',
          e.report?.stable?'Stationary':e.report?.gaps?.join(', ')].join(' · ') :
        e.name || e.error || e.reason || e.strategy || e.instruction || e.goal || e.round_instruction ||
        e.status || e.phase || e.value || e.probe || (e.version ? 'v'+e.version : e.kind);
      row.append(el('time','',fmtTime((e.time||e.updated)*1000)),
        el('span','tag '+(act?stateClass(e.state):issue(e)?'bad':e.kind==='tool'?'ok':''),label),
        el('span','event-title',title));
      if (e.elapsed_ms != null) row.append(el('span','small',Math.round(e.elapsed_ms)+' ms'));
      box.append(item);
    }
  });
}
function render(d) {
  const id = d.task && d.task.id;
  if (id !== lastJob) {
    lastJob = id;
    by('events')._key = by('steps')._key = '';
    by('events').scrollTop = by('steps').scrollTop = 0;
    by('goal').classList.remove('open'); text('more','Show full goal');
  }
  text('station',d.cell); text('connection',d.finished?'Monitoring ended':'Connected locally');
  by('connection').className = d.finished ? 'led' : 'led live';
  show('error',false);
  updateJobs(d); taskInfo(d); controls(d); cameras(d.cameras); arms(d.arms);
  progress(d.task); plan(d.task); events(d.task);
}
function disconnect(finished=false) {
  connected = false;
  for (const card of cards.values()) blankFeed(card,finished?'Monitoring ended':'Disconnected');
  text('cam-count','Offline');
  if (data) { controls(data); arms(data.arms.map(a=>({id:a.id,state:'idle'}))); }
  if (!finished) {
    text('connection','Connection lost'); by('connection').className='led error';
    text('error','Monitor disconnected. Live feeds are hidden and task history may be stale. Reconnecting…');
    show('error',true);
  }
}
async function poll() {
  clearTimeout(pollTimer);
  const ticket = ++serial;
  try {
    const r = await fetch('/api/state' + (selected?'?job='+encodeURIComponent(selected):''),{signal:AbortSignal.timeout(2500)});
    if (ticket!==serial) return;
    if (!r.ok) { if (r.status===404) selected=''; throw Error('Could not read workcell status'); }
    const snapshot = await r.json();
    if (ticket!==serial) return;
    if (snapshot.instance !== document.querySelector('[name=fpma-instance]').content) {
      stopping=true; window.location.reload(); return;
    }
    data=snapshot; connected=true; render(data);
    if (data.finished) { stopping=true; disconnect(true); }
  } catch (e) {
    if (ticket===serial) disconnect();
  } finally {
    if (ticket===serial && !stopping) pollTimer=setTimeout(poll,connected?750:1600);
  }
}
async function control(payload) {
  if (busy || !connected) return;
  busy=true; controls(data);
  try {
    const r = await fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json',
      'X-FPMA-Token':document.querySelector('[name=fpma-token]').content},body:JSON.stringify(payload),signal:AbortSignal.timeout(5000)});
    const response = await r.json();
    if (!response.ok) throw Error(response.error);
    notice('Request submitted'); by('advice').value='';
  } catch (e) { notice(e.message || 'Request failed. Check task status.'); }
  finally { busy=false; poll(); }
}
function request(action, reply) {
  const j = data.task;
  const payload = {action, job:j.id, version:j.version, question:j.question, text:reply};
  if (action==='pause') { control(payload); return; }
  const tips = {cancel:['Cancel this task?','You cannot resume a cancelled task. Motion commands already sent can still run.'],
    resume:['Resume task?','The task will resume where it paused. The arms may move.'],
    advise:['Send your reply?','The task may resume and move the arms after you reply.']};
  const dialog=by('confirm');
  dialogRequest=payload;
  dialog.querySelector('h3').textContent=tips[action][0];
  dialog.querySelector('p').textContent=tips[action][1]+(reply?'\n'+reply:'');
  dialog.returnValue='back'; dialog.showModal();
}
by('confirm').onclose=()=>{ if (by('confirm').returnValue==='ok') control(dialogRequest); };
by('zoom').querySelector('button').onclick=()=>by('zoom').close();
by('zoom').onclose=()=>{zoomId=''; by('zoom').querySelector('img').removeAttribute('src');};
by('pause').onclick=()=>request('pause');
by('cancel').onclick=()=>request('cancel');
by('resume').onclick=()=>request('resume');
by('reply').onsubmit=e=>{ e.preventDefault(); const value=by('advice').value.trim(); if (value) request('advise',value); };
by('retry').onclick=()=>request('advise','/retry');
by('extend').onclick=()=>request('advise','/extend');
by('more').onclick=()=>{const open=by('goal').classList.toggle('open');text('more',open?'Show less':'Show full goal');};
by('history').onchange=()=>{selected=by('history').value; controls({...data,controls:false});poll();};
by('fullscreen').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
for (const id of ['views','filters']) {
  by(id).querySelectorAll('button').forEach(b=>b.onclick=()=>{
    by(id).querySelectorAll('button').forEach(n=>n.classList.toggle('active',n===b));
    if(id==='views'){view=b.dataset.id;plan(data && data.task);}
    else {filter=b.dataset.id;events(data && data.task);}
  });
}
setInterval(()=>cards.forEach(refreshFeed),210);
function clock(){text('clock',fmtTime(Date.now()));}
clock(); setInterval(clock,1000); poll();
