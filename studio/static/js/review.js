/* Review tab: approve, reject or flag a labeled cell before it can train on (studio/review.py). A rejected cell never trains; a
pending or flagged one is held out until a person decides.
A label that came from a card scan in the app (studio/import_scans.py) is the value a health worker left or typed: nobody has checked it
against the card. For those cells the row also shows what the app reported, the online model's reads, this Studio's own reader's read
(studio/scan_review.py), and a box to type what the card really says. "Card scans from the app" lists them, most likely wrong first. */
let RV={card:null,show:'needs_attention',source:'',cells:[],scan:0};
async function rvInit(){try{const cs=await api('/api/cards'),sel=$('rvcard'),cur=sel.value;
 sel.innerHTML=cs.filter(c=>!c.error).map(c=>`<option value="${esc(c.id)}">${esc(c.id)}</option>`).join('');
 sel.value=[...sel.options].some(o=>o.value===cur)?cur:(RV.card&&[...sel.options].some(o=>o.value===RV.card)?RV.card:(cs[0]||{}).id||'');
 RV.card=sel.value;rvLoad()}catch(e){$('rvlist').innerHTML=`<span class="bad">${esc(e.message)}</span>`}}
function rvCard(v){RV.card=v;rvLoad()}
function rvShowSet(v){RV.show=v;rvLoad()}
function rvSourceSet(v){RV.source=v;rvLoad()}
async function rvLoad(){if(!RV.card)return;if(RV.source==='gold')return gdLoad();const el=$('rvlist');el.innerHTML='<div class="tag">Loading…</div>';
 try{const r=await api(`/api/card/${encodeURIComponent(RV.card)}/review?show=${RV.show}${RV.source?`&source=${RV.source}&order=priority`:''}`);RV.cells=r.cells;RV.scan=r.scan_cells||0;rvRender()}catch(e){el.innerHTML=`<span class="bad">${esc(e.message)}</span>`}}
function rvScanNote(){const n=RV.scan,el=$('rvscannote');
 el.innerHTML=n?`<b>${n}</b> label${n===1?'':'s'} from card scans in the app ${n===1?'is':'are'} waiting for a reviewer and ${n===1?'does':'do'} not train or score until approved.${RV.source?'':' <a onclick="$(\'rvsource\').value=\'scan\';rvSourceSet(\'scan\')">Show them, most likely wrong first &rarr;</a>'}`:''}
function rvVotes(c){if(!c.vote_values)return c.model_value?`Online model: <b>${esc(c.model_value)}</b>`:'';
 const v=c.vote_values.split('|').map(s=>s.trim()),lab=(c.label||'').trim();
 return 'Online model reads: '+v.map(x=>`<b${x!==lab?' class="warn"':''}>${x===''?'<i>nothing</i>':esc(x)}</b>`).join(' &middot; ')+(c.votes_agree===false?' <span class="warn">(they disagree)</span>':'')}
function rvReferee(c){if(c.referee_text==null)return '';const v=c.referee_agrees;
 return `Digit referee: <b${v===false?' class="warn"':''}>${c.referee_text===''?'<i>no digits</i>':esc(c.referee_text)}</b> <span class="tag">${v===true?'matches the label':v===false?'differs from the label':'unsure'}</span>`}
function rvReader(c){if(c.reader_text==null)return '';const same=c.reader_text===(c.label||'');
 return `This Studio's reader: <b${same?'':' class="warn"'}>${c.reader_text===''?'<i>nothing</i>':esc(c.reader_text)}</b> <span class="tag">${Math.round(100*(c.reader_confidence||0))}% sure</span>`}
function rvEvidence(c){if(c.source!=='scan')return '';
 const audit=c.audit_stratum?`<div class="tag">Audit sample: ${esc(c.audit_stratum.split('|')[1])} &middot; approve it if the card says the same, correct it if not</div>`:'';
 const origin=c.origin==='corrected'?'the health worker typed this value':c.origin==='unchanged'?'the health worker left the model\'s value':c.origin==='reviewed'?'typed by a reviewer':'';
 return `<div class="tag">${[origin?`From the app: ${origin}`:'',rvVotes(c),rvReader(c),rvReferee(c)].filter(Boolean).join(' &nbsp;|&nbsp; ')}</div>`+
  (c.status==='pending'||c.status==='flagged'?`<div class="tag ${c.priority<3?'warn':''}">${c.agreed?'The model\'s reads agree, and so does a second reader':esc(c.priority_reason.charAt(0).toUpperCase()+c.priority_reason.slice(1))}</div>`:'')+audit}
function rvRender(){const el=$('rvlist');$('rvcount').textContent=`${RV.cells.length} cell${RV.cells.length===1?'':'s'}`;rvScanNote();
 if(!RV.cells.length){el.innerHTML='<div class="tag">Nothing here for this filter.</div>';return}
 el.innerHTML=RV.cells.map((c,i)=>`<div style="display:flex;gap:10px;align-items:center;padding:8px 0;border-top:1px solid var(--line)">
  <img alt="the labeled cell" style="height:56px;max-width:160px;object-fit:contain;border:1px solid var(--line);background:#fff" src="/api/card/${encodeURIComponent(RV.card)}/crop/${encodeURIComponent(c.field)}/${encodeURIComponent(c.col)}/${encodeURIComponent(c.page)}.png">
  <div style="flex:1 1 auto;min-width:0">${c.source==='scan'?`<input id="rvlabel${i}" value="${esc(c.label)}" aria-label="what the cell says" style="width:120px;font-weight:600" onkeydown="if(event.key==='Enter')rvSave(${i})">`:`<b>${esc(c.label)||'<i>blank</i>'}</b>`} <span class="tag">${esc(c.field)} &middot; page ${esc(c.page)} &middot; ${esc(c.col)}</span>${c.reason?`<div class="tag warn">${esc(c.reason)}</div>`:''}${rvEvidence(c)}</div>
  <span class="badge ${c.status==='approved'?'bg-green-lt':c.status==='rejected'?'bg-red-lt':c.status==='flagged'?'bg-orange-lt':'bg-secondary-lt'}">${esc(c.status)}</span>
  ${c.source==='scan'?`<button class="btn" onclick="rvSave(${i})" title="approve the label in the box: as it is, or as you corrected it">Save and approve</button>`:`<button class="btn" onclick="rvSet(${i},'approved')">Approve</button>`}<button class="btn" onclick="rvSet(${i},'rejected')">Reject</button><button class="btn" onclick="rvSet(${i},'flagged')">Flag</button>
  </div>`).join('')}
async function rvSet(i,status){const c=RV.cells[i];try{await api(`/api/card/${encodeURIComponent(RV.card)}/review/set`,{method:'POST',body:JSON.stringify({page:c.page,field:c.field,col:c.col,status,reviewer:($('rvreviewer').value||'').trim()})});rvLoad()}catch(e){alert(e.message)}}
/* a card-scan cell: the box holds the label. Unchanged = approve it; changed = replace the label, then approve (scan_review.relabel). */
async function rvSave(i){const c=RV.cells[i],v=($('rvlabel'+i).value||'').trim(),who=($('rvreviewer').value||'').trim();
 if(!v){alert('Type what the cell says, or use Reject if it cannot be read.');return}
 try{await api(`/api/card/${encodeURIComponent(RV.card)}/review/relabel`,{method:'POST',body:JSON.stringify({page:c.page,field:c.field,col:c.col,label:v,reviewer:who})});rvLoad()}catch(e){alert(e.message)}}
async function rvMigrate(){if(!RV.card)return;try{const r=await api(`/api/card/${encodeURIComponent(RV.card)}/review/migrate`,{method:'POST',body:'{}'});alert(r.skipped||`Seeded: ${r.approved} approved, ${r.pending} pending`);rvLoad()}catch(e){alert(e.message)}}
/* Gold set (studio/gold.py): pages no reader ever trains on, read blind. One crop at a time and nothing else on screen: no label, no
model read, no other reader's answer. Each reader's answers are kept apart under the initials in the Reviewer box; a cell's gold label is
what two readers answered independently, and a third reader settles the cells the first two differ on. */
let GD={cell:null,disputed:false};
const GD_HINT={number:'a number',date:'a date, like 12/3/26',bp:'a blood pressure, like 120/80'};
function gdThird(v){GD.disputed=v;gdLoad()}
async function gdLoad(){const el=$('rvlist'),who=($('rvreviewer').value||'').trim(),card=encodeURIComponent(RV.card);$('rvscannote').innerHTML='';
 if(!who){$('rvcount').textContent='';el.innerHTML='<div class="tag warn">Type your initials in the Reviewer box, then choose the gold set again: each reader\'s answers are kept apart.</div>';return}
 try{const n=await api(`/api/card/${card}/gold/next?reader=${encodeURIComponent(who)}&disputed=${GD.disputed?1:0}`),c=GD.cell=n.cells[0]||null;
  $('rvcount').textContent=`${n.done} of ${n.total} read`;
  const third=`<label class="tag" style="display:block;margin:8px 0"><input type="checkbox" ${GD.disputed?'checked':''} onchange="gdThird(this.checked)"> I am the third reader: show only the cells two readers answered differently</label>`;
  if(!c){el.innerHTML=third+`<div class="tag">${n.total?'Nothing left for you here. Thank you.':(GD.disputed?'No cells are in dispute yet.':'This card has no gold set yet (python studio/gold.py freeze CARD).')}</div>`;return}
  el.innerHTML=third+`<div style="display:flex;gap:16px;align-items:center;padding:12px 0;border-top:1px solid var(--line)">
   <img alt="the cell to read" style="height:120px;max-width:420px;object-fit:contain;border:1px solid var(--line);background:#fff" src="/api/card/${card}/crop/${encodeURIComponent(c.field)}/${encodeURIComponent(c.col)}/${encodeURIComponent(c.page)}.png">
   <div><div class="tag">Type exactly what is written: ${esc(GD_HINT[c.kind]||c.kind)}. Bangla or Western digits both work.</div>
    <input id="gdtext" aria-label="what the cell says" style="width:180px;font-size:20px;font-weight:600;margin:6px 0" onkeydown="if(event.key==='Enter')gdSave('')">
    <div><button class="btn" onclick="gdSave('')">Save (Enter)</button> <button class="btn" onclick="gdSave('empty')" title="nothing is written in this cell">Empty cell</button> <button class="btn" onclick="gdSave('unreadable')" title="something is written but it cannot be read">Cannot read</button></div>
    <div class="tag" id="gdnote"></div></div></div>`;
  $('gdtext').focus()}catch(e){el.innerHTML=`<span class="bad">${esc(e.message)}</span>`}}
async function gdSave(note){const c=GD.cell;if(!c)return;const text=note?'':($('gdtext').value||'').trim();
 if(!note&&!text){$('gdnote').textContent='Type what the cell says, or use Empty cell or Cannot read.';return}
 try{await api(`/api/card/${encodeURIComponent(RV.card)}/gold/read`,{method:'POST',body:JSON.stringify({reader:($('rvreviewer').value||'').trim(),page:c.page,field:c.field,col:c.col,text,note})});gdLoad()}
 catch(e){$('gdnote').innerHTML=`<span class="bad">${esc(e.message)}</span>`}}
