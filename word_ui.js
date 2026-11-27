/* Word-level review for a single recording. All recognition stays with the local service. */
(() => {
  'use strict';
  const dialog=document.createElement('dialog');
  dialog.id='word-dialog';
  dialog.setAttribute('aria-labelledby','word-title');
  dialog.innerHTML=`
    <div class="dialog-head"><div><h2 id="word-title">校对录音</h2><p id="word-time"></p></div>
      <form method="dialog"><button type="submit" class="icon-btn" aria-label="关闭校对"><svg class="icon" aria-hidden="true"><use href="#i-close"/></svg></button></form>
    </div>
    <div class="word-body">
      <div class="word-section-head"><h3>逐词听校</h3><span id="word-alignment"></span></div>
      <p class="word-note" id="word-hint"></p>
      <div id="word-chips" aria-label="录音中的词"></div>
      <p id="word-raw"></p>
      <div id="word-editor" hidden>
        <label for="word-new" id="word-label">修改用词</label>
        <div class="word-editor-line"><input id="word-new" type="text" autocomplete="off">
          <button type="button" class="word-action" id="word-listen">重听</button>
          <button type="button" class="word-action accent" id="word-save">保存改词</button></div>
        <audio id="word-full-audio" controls preload="none" aria-label="整段原录音" hidden></audio>
      </div>
      <div class="word-section-head word-ai-head"><h3>AI 纠错建议</h3><button type="button" class="word-action" id="word-ai">检查用词</button></div>
      <p id="word-ai-status" class="word-note"></p><div id="word-suggestions"></div>
      <details id="word-original-box" hidden><summary>查看初次识别原稿</summary><p id="word-original-text"></p></details>
      <p id="word-feedback" role="status" hidden></p>
      <button type="button" class="word-action" id="word-refresh" hidden>读取最新稿</button>
      <button type="button" class="word-action" id="word-analyze" hidden>重新定位</button>
    </div>`;
  const style=document.createElement('style');
  style.textContent=`
    #word-dialog{width:min(680px,calc(100vw - 24px));max-height:85dvh;overflow:auto}
    #word-dialog h3{font-size:15px;margin:0}#word-time,#word-dialog .word-note,#word-alignment{font-size:12px;line-height:1.7;color:var(--secondary)}
    #word-dialog .dialog-head{position:sticky;top:0;background:#202324;z-index:1}#word-time{margin-top:3px}
    .word-body{padding:20px 24px 23px}.word-section-head,.word-editor-line,.word-actions{display:flex;align-items:center;gap:8px}
    .word-section-head{justify-content:space-between;flex-wrap:wrap}.word-ai-head{border-top:1px solid var(--line);padding-top:16px;margin-top:20px}
    #word-chips,#word-raw{margin:12px 0;white-space:pre-wrap;overflow-wrap:anywhere;line-height:2.2;font-size:16px}
    #word-chips:empty,#word-raw:empty{display:none}.word-token{display:inline;border:0;border-bottom:1px solid #68977c;border-radius:3px;padding:1px 1px 2px;margin:0 1px;background:transparent;color:var(--text);font:inherit;line-height:1.75;cursor:pointer;overflow-wrap:anywhere;max-width:100%}
    .word-token[data-located="false"]{border-bottom:1px dotted #89938f;color:#c0c8c1}.word-token:hover,.word-token[aria-pressed="true"]{background:#35553f;color:#e2f5e7}
    #word-editor{padding:10px 12px 12px;background:#1a201c;border:1px solid #36463c;border-radius:8px}
    #word-editor label{display:block;font-size:12px;color:#b2c4b8;margin-bottom:7px;overflow-wrap:anywhere}#word-full-audio{display:block;width:min(100%,430px);margin-top:8px}
    .word-editor-line{flex-wrap:wrap}.word-editor-line input{flex:1 1 120px;min-width:70px;padding:7px 8px;border:1px solid #526256;border-radius:5px;background:#171b19;color:var(--text);font:inherit}
    #word-dialog button:focus-visible,#word-dialog input:focus-visible{outline:2px solid #a9d7b5;outline-offset:2px}
    .word-action{padding:5px 9px;min-height:31px;color:#d2ded4;background:#292f2b;border:1px solid #455048;border-radius:6px;font:inherit;font-size:12px;cursor:pointer}
    .word-action.accent{background:#bdddc5;color:#1e3324;border-color:#bdddc5}.word-action:disabled{opacity:.48;cursor:default}
    #word-suggestions{display:grid;gap:8px}.word-item{padding:10px 0 4px;border-top:1px solid #383e39;overflow-wrap:anywhere}.word-item p{margin:0 0 6px;font-size:14px;line-height:1.6}
    .word-item del{color:#c6ada4}.word-item ins{color:#b8ddc1;text-decoration:none}.word-item small{display:block;color:var(--secondary);margin:4px 0 7px;font-size:12px}
    #word-feedback{font-size:13px;color:#c3dbc9;margin:12px 0 5px;overflow-wrap:anywhere}#word-feedback[data-error=true]{color:#e7b795}
    #word-original-box{border-top:1px solid var(--line);margin-top:16px;padding-top:8px;color:var(--secondary);font-size:13px}#word-original-text{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.8}
    @media(max-width:600px){.word-body{padding:16px}.word-token{line-height:1.95}.word-action{min-height:36px}#word-chips{line-height:2.4}}
  `;
  document.head.append(style);document.body.append(dialog);
  const by=id=>dialog.querySelector('#'+id);
  const chips=by('word-chips'), editor=by('word-editor'), input=by('word-new'), suggestions=by('word-suggestions');
  const audioTime=new Intl.NumberFormat('zh-CN',{minimumFractionDigits:2,maximumFractionDigits:2});
  let active=null, session=0, responseSeq=0, timer=null, noticeTimer=null;
  let audioContext=null, playing=null, audioRequest=null, soundSeq=0;
  const suggestionKey=s=>JSON.stringify([s.start_char,s.end_char,s.original,s.replacement]);
  const located=w=>Number.isFinite(w?.start)&&Number.isFinite(w?.end)&&w.start>=0&&w.end>w.start;
  const timingLabel=w=>w?.timing_source==='homophone'?'同音定位':w?.timing_source==='edited_span'?'沿用原词时间':'原词定位';
  function message(text,bad=false){const note=by('word-feedback');note.textContent=text;note.hidden=!text;note.dataset.error=String(bad);}
  function setText(node,text){if(node.textContent!==text)node.textContent=text;}
  function localDate(clip){
    const date=new Date(clip.sent_at || clip.started_at || '');
    return Number.isFinite(date.getTime())?date.toLocaleString('zh-CN',{hour12:false}):'';
  }
  function stopWord(){
    soundSeq++;
    if(audioRequest)audioRequest.abort();audioRequest=null;
    if(playing){try{playing.stop();}catch{}playing.disconnect();playing=null;}
    const full=by('word-full-audio');full.pause();full.hidden=true;
  }
  function silentClose(){
    clearTimeout(timer);clearTimeout(noticeTimer);noticeTimer=null;stopWord();session++;active=null;
  }
  dialog.addEventListener('close',silentClose);
  dialog.addEventListener('click',event=>{
    if(event.target!==dialog)return;
    const r=dialog.getBoundingClientRect();
    if(event.clientX<r.left||event.clientX>r.right||event.clientY<r.top||event.clientY>r.bottom)dialog.close();
  });
  async function json(path,data) {
    const opts=data?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}:{cache:'no-store'};
    const res=await fetch(path,opts);const result=await res.json().catch(()=>({}));
    if(!res.ok || result.ok===false){
      const e=new Error(result.error || '未能读取校对数据，请稍后重试。');e.status=res.status;throw e;
    }
    return result;
  }
  function showError(e) {
    if(e.status===409){active.conflict=true;by('word-refresh').hidden=false;setBusy(false);message('这条录音的文字已更新。可以先复制未保存的改词，再读取最新稿。',true);}
    else message(e.message || '操作失败，请稍后重试。',true);
  }
  function setBusy(busy) {
    if(!active)return;
    active.saving=busy;by('word-save').disabled=busy || active.conflict;
    by('word-ai').disabled=busy || active.conflict || ['queued','processing'].includes(active.analysis?.correction_status);
    for(const b of suggestions.querySelectorAll('button'))b.disabled=busy || active.conflict;
  }
  function refreshLater(analysis) {
    clearTimeout(timer);
    if(![analysis.status,analysis.alignment_status,analysis.correction_status].some(s=>s==='queued'||s==='processing'))return;
    timer=setTimeout(()=>load(),650);
  }
  async function load(post) {
    if(!active || active.conflict)return;
    clearTimeout(timer);clearTimeout(noticeTimer);noticeTimer=null;
    const snap=session, seq=++responseSeq, {id,revision}=active;
    try{
      const url=post?'/api/words':'/api/words?id='+encodeURIComponent(id)+'&revision='+encodeURIComponent(revision);
      const analysis=await json(url,post?{id,revision,...post}:null);
      if(snap!==session || seq!==responseSeq)return;
      active.analysis=analysis;renderAnalysis();refreshLater(analysis);
    }catch(e){if(snap===session && seq===responseSeq){showError(e);setBusy(false);by('word-analyze').hidden=e.status===409;}}
  }
  function selection(w,button,play=true) {
    const a=active;if(!a || a.saving)return;
    if(a.selected)a.drafts.set(a.selected.start_char,input.value);
    if(a.token)a.token.setAttribute('aria-pressed','false');
    a.selected=w;a.token=button;button.setAttribute('aria-pressed','true');
    editor.hidden=false;updateListenButton(w);
    by('word-label').textContent='「'+w.text+'」 · '+(located(w)?timingLabel(w)+' · '+audioTime.format(w.start)+' – '+audioTime.format(w.end)+' 秒':'未定位，可直接改词');
    input.value=a.drafts.get(w.start_char)??w.text;
    by('word-save').disabled=a.saving||a.conflict;
    if(play && located(w))playWord(w);else stopWord();
  }
  function nearby(w) {
    const evidence={start:w.context_start,end:w.context_end};if(located(evidence))return evidence;
    const words=active?.analysis?.words || [];
    let before=null,after=null;
    for(const token of words){
      if(!located(token))continue;
      if(token.end_char<=w.start_char)before=token;
      else if(token.start_char>=w.end_char){after=token;break;}
    }
    if(!before && !after)return null;
    const start=before?Math.max(before.start,before.end-2):Math.max(0,after.start-2);
    const end=after?Math.min(after.end,start+6):before.end+2;
    return end>start?{start,end}:null;
  }
  function updateListenButton(w) {
    const btn=by('word-listen');
    btn.disabled=false;btn.textContent=located(w)?'重听原词':nearby(w)?'听附近原音':'听整段原音';
  }
  function showWords(words){
    const a=active,key=JSON.stringify(words);
    if(key===a.wordKey)return;
    a.wordKey=key;
    const frag=document.createDocumentFragment();
    for(const w of words){
      if(w.kind==='punct'||w.kind==='space'){frag.append(document.createTextNode(w.text));continue;}
      const btn=document.createElement('button');btn.type='button';btn.className='word-token';btn.textContent=w.text;
      btn.dataset.located=String(located(w));btn.setAttribute('aria-pressed','false');
      btn.title=located(w)?timingLabel(w)+' · 播放 '+audioTime.format(w.start)+' 至 '+audioTime.format(w.end)+' 秒':'未定位，可改词';
      btn.setAttribute('aria-label',w.text+'，'+btn.title);
      btn.onclick=()=>selection(w,btn);
      if(a.selected?.start_char===w.start_char && a.selected.text===w.text){a.token=btn;a.selected=w;btn.setAttribute('aria-pressed','true');updateListenButton(w);}
      frag.append(btn);
    }
    chips.replaceChildren(frag);
  }
  function showSuggestions(items){
    const a=active, textChars=Array.from(a.text);
    const unique=new Map();
    for(const s of items){
      if(!s || a.ignored.has(suggestionKey(s)) || textChars.slice(s.start_char,s.end_char).join('')!==s.original)continue;
      unique.set(suggestionKey(s),s);
    }
    const visible=[...unique.values()],key=JSON.stringify(visible);
    if(a.suggestKey===key)return;
    a.suggestKey=key;a.visible=visible;
    const frag=document.createDocumentFragment();
    for(const s of visible){
      const card=document.createElement('div');card.className='word-item';
      const line=document.createElement('p'), before=document.createElement('del'), after=document.createElement('ins');
      before.textContent=s.original || '（插入）';after.textContent=s.replacement || '（删除）';line.append(before,' → ',after);
      const reason=document.createElement('small');reason.textContent=s.reason || '';reason.hidden=!s.reason;
      const controls=document.createElement('div');controls.className='word-actions';
      const apply=document.createElement('button'),ignore=document.createElement('button');
      for(const btn of [apply,ignore]){btn.type='button';btn.className='word-action';btn.disabled=a.saving||a.conflict;}
      apply.textContent='采用';ignore.textContent='忽略';apply.setAttribute('aria-label','采用建议：'+s.original+' 改为 '+s.replacement);
      apply.onclick=()=>edit(s.start_char,s.end_char,s.original,s.replacement,true);
      ignore.onclick=()=>{a.ignored.add(suggestionKey(s));renderAnalysis();message('已在本次校对中忽略这条建议。');};
      controls.append(apply,ignore);card.append(line,reason,controls);frag.append(card);
    }
    suggestions.replaceChildren(frag);
  }
  function renderAnalysis(){
    const a=active,result=a.analysis||{},words=Array.isArray(result.words)?result.words:[];
    if(typeof result.text==='string')a.text=result.text;
    by('word-original-box').hidden=typeof a.original!=='string'||a.original===a.text;
    setText(by('word-original-text'),a.original||'');
    const counts=words.filter(w=>w.kind!=='punct' && w.kind!=='space'), matched=counts.filter(located).length;
    const working=[result.status,result.alignment_status].some(v=>v==='queued'||v==='processing');
    const label=working?'正在定位…':counts.length?matched+' / '+counts.length+' 个词已定位':result.status==='error'?'定位未完成':'暂无词时间';
    setText(by('word-alignment'),label);
    const alignError=result.alignment_error || (result.status==='error' && result.error) || '';
    setText(by('word-hint'),alignError || (matched?'点词重听并改字，虚线表示尚未定位。':working?'对齐完成后可以点词重听。':'虚线词可修改，暂时没有对应音频位置。'));
    by('word-analyze').hidden=working || !['error','unavailable','unmatched','partial'].some(s=>s===result.status || s===result.alignment_status);
    setText(by('word-raw'),words.length?'':a.text);
    showWords(words);showSuggestions(Array.isArray(result.suggestions)?result.suggestions:[]);
    const status=result.correction_status;
    const checks=status==='queued'||status==='processing';
    const checked=status==='ready';
    const ai=by('word-ai');ai.disabled=checks||a.saving||a.conflict;ai.textContent=checks?'正在检查…':checked?'再次检查':'检查用词';
    let info='逐条采用后才会改动稿件。';
    if(checks)info='正在检查用词，原稿仍可查看。';
    else if(status==='unavailable')info=result.correction_error || '本地纠错模型暂不可用。';
    else if(a.visible.length)info=a.visible.length+' 条建议，逐条采用后才会改动稿件。';
    else if(checked)info=a.ignored.size?'其余建议已忽略。':'检查完成，没有待处理的建议。';
    setText(by('word-ai-status'),info);
  }
  async function edit(start,end,expected,replacement,fromSuggestion=false){
    const a=active;if(!a || a.saving || a.conflict)return;
    if(expected===replacement){message('用词没有变化。');return;}
    const snap=session;setBusy(true);clearTimeout(timer);responseSeq++;message('正在保存…');
    try{
      const result=await json('/api/word-edit',{id:a.id,revision:a.revision,start_char:start,end_char:end,expected,replacement});
      if(snap!==session)return;
      // Every suggestion belongs to the exact transcript revision the model checked.
      const recheck=fromSuggestion && a.visible.length>1;
      a.text=result.text;a.revision=result.transcript_revision;a.analysis=null;a.selected=null;a.token=null;a.drafts.clear();a.ignored.clear();a.wordKey=null;a.suggestKey=null;
      editor.hidden=true;stopWord();a.hooks.onEdited(a.text,a.revision);renderAnalysis();
      message(recheck?'建议已采用，正在按新稿复查其余用词。':'改词已保存。');load({correct:recheck});
    }catch(e){if(snap===session)showError(e);}
    finally{if(snap===session)setBusy(false);}
  }
  by('word-save').onclick=()=>{const w=active?.selected;if(w)edit(w.start_char,w.end_char,w.text,input.value);};
  by('word-listen').onclick=async()=>{
    const a=active,w=a?.selected;if(!w)return;
    const region=located(w)?w:nearby(w);
    if(region){playWord(region);return;}
    stopWord();a.hooks.pause();const full=by('word-full-audio');full.hidden=false;
    const url=a.hooks.audioURL();if(full.src!==url)full.src=url;
    try{await full.play();}catch(e){if(active===a && e.name!=='AbortError')message('无法播放这段原录音。',true);}
  };
  by('word-ai').onclick=()=>{if(!active)return;message('');by('word-ai').disabled=true;load({correct:true,force:active.analysis?.correction_status==='ready'});};
  by('word-analyze').onclick=()=>{message('');load({correct:false,force:true});};
  by('word-refresh').onclick=async()=>{
    if(!active)return;
    const snap=session,hooks=active.hooks;
    try{const current=await hooks.getClip();if(snap!==session)return;if(current)open(current,hooks);else message('找不到这条录音。',true);}
    catch(e){if(snap===session)message(e.message,true);}
  };
  function open(clip,hooks){
    silentClose();
    active={id:String(clip.id),revision:clip.transcript_revision || 0,text:clip.transcript||'',original:clip.original_transcript,hooks,analysis:null,ignored:new Set(),visible:[],drafts:new Map(),wordKey:null,suggestKey:null,selected:null,token:null,conflict:false,saving:false,wav:null};
    chips.replaceChildren();suggestions.replaceChildren();editor.hidden=true;by('word-refresh').hidden=true;by('word-original-box').open=false;by('word-original-box').hidden=true;
    setText(by('word-time'),localDate(clip));setText(by('word-raw'),active.text);setText(by('word-alignment'),'正在读取…');setText(by('word-hint'),'');setText(by('word-ai-status'),'');
    by('word-analyze').hidden=true;by('word-ai').disabled=true;message('');
    if(!dialog.open)dialog.showModal();
    load({correct:false});
  }
  async function rangeBytes(url,start,end,signal) {
    const response=await fetch(url,{headers:{Range:'bytes='+start+'-'+end},signal});
    if(response.status!==206){
      if(response.body)response.body.cancel().catch(()=>{});
      throw new Error('暂时无法读取这段原音，请检查录音文件。');
    }
    return response.arrayBuffer();
  }
  function wavHeader(buffer) {
    const data=new DataView(buffer),name=i=>String.fromCharCode(...new Uint8Array(buffer,i,4));
    if(buffer.byteLength<44 || name(0)!=='RIFF'||name(8)!=='WAVE')throw new Error('原录音格式无法读取。');
    let fmt;
    for(let i=12;i+8<=buffer.byteLength;){
      const len=data.getUint32(i+4,true),body=i+8,type=name(i);
      if(type==='fmt ' && len>=16 && body+16<=buffer.byteLength){
        if(data.getUint16(body,true)!==1 || data.getUint16(body+14,true)!==16)throw new Error('逐词播放需要 16 位 PCM 录音。');
        fmt={channels:data.getUint16(body+2,true),rate:data.getUint32(body+4,true),stride:data.getUint16(body+12,true)};
      }
      if(type==='data' && fmt && fmt.rate>0 && fmt.channels>0 && fmt.stride===fmt.channels*2)
        return {...fmt,offset:body,frames:Math.floor(len/fmt.stride)};
      i=body+len+(len%2);
    }
    throw new Error('找不到原录音的音频数据。');
  }
  async function playWord(w){
    const a=active;if(!a || !located(w))return;
    stopWord();a.hooks.pause();
    const seq=soundSeq,controller=new AbortController();audioRequest=controller;
    try{
      const AudioCtx=window.AudioContext || window.webkitAudioContext;
      if(!AudioCtx)throw new Error('当前浏览器不支持分词播放，请用 Edge、Chrome 或 Safari 打开。');
      if(!audioContext)audioContext=new AudioCtx();
      if(audioContext.state==='suspended')await audioContext.resume();
      if(seq!==soundSeq)return;
      const url=a.hooks.audioURL();
      if(!a.wav)a.wav=wavHeader(await rangeBytes(url,0,4095,controller.signal));
      if(seq!==soundSeq)return;
      const h=a.wav,first=Math.min(h.frames,Math.max(0,Math.floor(w.start*h.rate))),last=Math.min(h.frames,Math.ceil(w.end*h.rate));
      if(last<=first)throw new Error('这段时间超出了原录音的长度。');
      const raw=await rangeBytes(url,h.offset+first*h.stride,h.offset+last*h.stride-1,controller.signal);
      if(seq!==soundSeq)return;
      const frames=Math.min(last-first,Math.floor(raw.byteLength/h.stride));
      if(!frames)throw new Error('这一词段没有可播放的音频。');
      const data=new DataView(raw),audio=audioContext.createBuffer(h.channels,frames,h.rate);
      for(let channel=0;channel<h.channels;channel++){
        const out=audio.getChannelData(channel);
        for(let i=0;i<frames;i++)out[i]=data.getInt16(i*h.stride+channel*2,true)/32768;
      }
      const source=audioContext.createBufferSource();source.buffer=audio;source.connect(audioContext.destination);
      source.onended=()=>{if(playing===source){playing=null;source.disconnect();}};
      playing=source;source.start();
    }catch(e){if(seq===soundSeq && e.name!=='AbortError')message(e.message || '无法播放原录音。',true);}
  }
  function notify(){
    if(!active || active.saving || active.conflict || !active.analysis || noticeTimer!==null)return;
    // A final transcript can appear before its automatic correction job has been queued.
    if(active.analysis.correction_status!=='not_requested')return;
    noticeTimer=setTimeout(()=>{noticeTimer=null;load();},900);
  }
  window.voiceWordTools={open,notify};
  window.dispatchEvent(new Event('word-tools-ready'));
})();
