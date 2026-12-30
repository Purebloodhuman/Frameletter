"use strict";
const $ = id => document.getElementById(id);
const base = () => "/api/jobs/" + job.id;
const presets = {bottom:[.03,.70,.94,.28],top:[.03,.02,.94,.28],full:[0,0,1,1]};
let job, entries=[], region=presets.bottom.slice(), editing=null, pending=false, previewAt=0, drag=null;
let filtered=[], latestEnds=[], rendered=0, selectedLine=null;
let suggestions=new Map(), comparing=false, deciding=false;
let selecting=false, selectionAnchor=null, lastDeletion=null, changingLines=false;
const checkedLines=new Set();
const batchSize=100;
const coords=["cx","cy","cw","ch"];
async function api(url,data){
  const opt=data===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json","X-Frameletter":"1"},body:JSON.stringify(data)};
  const res=await fetch(url,opt);
  const value=await res.json();
  if(!res.ok) throw Error(value.error||"The request failed.");
  return value;
}
function report(error){
  const dialog=$("dialog").open;
  const el=$(dialog?"dialogError":"message");
  el.classList.remove("success");
  el.hidden=false; el.textContent=error.message||"The request could not finish.";
}
function action(id,fn){$(id).onclick=async ev=>{try{await fn(ev)}catch(e){report(e)}}}
function clock(ms,full=false){
  const pad=n=>String(n).padStart(2,"0");
  const s=Math.floor(ms/1000), h=Math.floor(s/3600);
  return (h||full?pad(h)+":":"")+pad(Math.floor(s/60)%60)+":"+pad(s%60)+(full?"."+String(ms%1000).padStart(3,"0"):"");
}
function millis(t){
  const m=/^(\d+):([0-5]\d):([0-5]\d)[.,](\d{3})$/.exec(t.trim());
  if(!m)throw Error("Use hh:mm:ss.mmm for each time.");
  return ((+m[1]*60 + +m[2])*60 + +m[3])*1000 + +m[4];
}
const regionBox=$("regionBox");
const grips=["nw","n","ne","e","se","s","sw","w"].map(edge=>{
  const grip=document.createElement("span");
  grip.dataset.edge=edge;
  grip.setAttribute("aria-hidden","true");
  grip.style.cursor=edge+"-resize";
  regionBox.append(grip);
  return grip;
});
function placeGrips(){
  const [x,y,w,h]=region;
  const width=parseFloat($("picture").style.width),height=parseFloat($("picture").style.height);
  if(!width||!height)return;
  // Keep the dots in view at the frame edges and separate their hit areas on thin boxes.
  const inset=Math.min(6,w*width/5,h*height/5);
  regionBox.style.setProperty("--dot",2*inset+"px");
  regionBox.style.setProperty("--hit-width",w*width*.45+"px");
  regionBox.style.setProperty("--hit-height",h*height*.45+"px");
  for(const grip of grips){
    const edge=grip.dataset.edge;
    const u=edge.includes("w")?0:edge.includes("e")?1:.5;
    const v=edge.includes("n")?0:edge.includes("s")?1:.5;
    grip.style.left=clamp((x+u*w)*width,inset,width-inset)-x*width+"px";
    grip.style.top=clamp((y+v*h)*height,inset,height-inset)-y*height+"px";
  }
}
function overlay(){
  const [x,y,w,h]=region;
  Object.assign(regionBox.style,{left:x*100+"%",top:y*100+"%",width:w*100+"%",height:h*100+"%"});
  placeGrips();
  coords.forEach((id,i)=>$(id).value=+(region[i]*100).toFixed(2));
}
function fit(){
  if(!job)return;
  const bounds=monitor.getBoundingClientRect();
  const scale=Math.min(bounds.width/job.width,bounds.height/job.height);
  // Keep the still, region coordinates and playback surface on identical bounds.
  for(const surface of [$("picture"),player]){
    surface.style.width=job.width*scale+"px";
    surface.style.height=job.height*scale+"px";
  }
  viewer.classList.toggle("narrow-video",bounds.width-job.width*scale>1);
  placeGrips();
}
new ResizeObserver(fit).observe($("monitor"));
const player=$("player"), seek=$("seek"), viewer=document.querySelector(".viewer");
const reducedMotion=matchMedia("(prefers-reduced-motion: reduce)");
let scrubbing=false, frameTimer, followFrame;
function markCurrent(row,current){
  row.classList.toggle("current",current);
  if(current)row.setAttribute("aria-current","time");
  else row.removeAttribute("aria-current");
}
function highlightLine(lineId){
  if(selectedLine===lineId)return;
  const previous=$("line-"+selectedLine);
  if(previous)markCurrent(previous,false);
  selectedLine=lineId;
  const row=$("line-"+lineId);
  if(row)markCurrent(row,true);
}
function subtitleAt(ms){
  // Rows are sorted by start. Prefer the latest active line when edits overlap.
  let low=0,high=filtered.length;
  while(low<high){
    const mid=Math.floor((low+high)/2);
    if(filtered[mid].start<=ms)low=mid+1;
    else high=mid;
  }
  for(let i=low-1;i>=0 && latestEnds[i]>ms;i--){
    const row=filtered[i];
    if(comparing?row.lines.some(line=>line.start<=ms && ms<line.end):ms<row.end)return i;
  }
  return -1;
}
function syncSubtitle(ms,reveal=false){
  if($("reviewPanel").hidden||changingLines||deciding)return;
  const index=subtitleAt(ms), id=filtered[index]?.id??null;
  if(!reveal && id===selectedLine)return;
  if(index>=rendered)appendRows(index+batchSize);
  highlightLine(id);
  if(id===null||selecting||$("dialog").open)return;
  // Move only the transcript, without changing page position or keyboard focus.
  const list=$("rows"), row=$("line-"+id);
  const offset=row.getBoundingClientRect().top-list.getBoundingClientRect().top;
  const delta=offset-Math.max(0,(list.clientHeight-row.offsetHeight)/2);
  const smooth=!reveal && !reducedMotion.matches && Math.abs(delta)<list.clientHeight/2;
  list.scrollTo({top:list.scrollTop+delta,behavior:smooth?"smooth":"instant"});
}
function followPlayback(){
  if(player.hidden||player.paused||$("reviewPanel").hidden)return;
  // Browser timeupdate events alone can miss a short caption entirely.
  if(!scrubbing&&!player.seeking)syncSubtitle(player.currentTime*1000);
  followFrame=requestAnimationFrame(followPlayback);
}
function startFollowing(){
  cancelAnimationFrame(followFrame);
  if(player.hidden||player.paused||$("reviewPanel").hidden)return;
  syncSubtitle(positionMs(),true);
  if(filtered.length)followFrame=requestAnimationFrame(followPlayback);
}
function updateTime(ms){
  previewAt=clamp(Math.round(ms),0,job.duration);
  seek.value=previewAt;
  $("time").textContent=clock(previewAt)+" / "+clock(job.duration);
  seek.setAttribute("aria-valuetext",$("time").textContent);
}
function showFrame(ms,lineId=null,repeat=false){
  cancelDrag();
  cancelAnimationFrame(followFrame);
  highlightLine(lineId);
  scrubbing=false;
  player.hidden=true; player.pause(); $("picture").hidden=false;
  playbackControls(false);
  updateTime(ms);
  clearTimeout(frameTimer);
  const load=()=>{$("frame").src=base()+"/frame?ms="+previewAt};
  // Holding an arrow key should not start a decoder for every key repeat.
  if(repeat)frameTimer=setTimeout(load,100);
  else load();
  fit();
}
function controlLabel(id,label,keys,alternate){
  const button=$(id);
  button.title=label+" ("+keys+")";
  button.setAttribute("aria-label",label);
  button.classList.toggle("alternate",alternate);
}
function playbackControls(playing){
  controlLabel("play",playing?"Pause to select frame":"Play video","Space or K",playing);
  regionHint();
}
function regionHint(){
  $("regionHint").textContent=!$("player").hidden?"Pause to adjust the region.":
    $("preset").value==="custom"?"Drag a handle to resize, inside to move, or outside to redraw.":
    "Drag on the frame to draw a custom region.";
}
function freezeFrame(){
  if(player.hidden)return;
  syncSubtitle(player.currentTime*1000);
  showFrame(player.currentTime*1000,$("reviewPanel").hidden?null:selectedLine);
}
player.onclick=freezeFrame;
player.onplaying=()=>{
  if(player.hidden)return;
  $("picture").hidden=true;
  startFollowing();
};
player.onpause=()=>{
  if(player.paused && !player.seeking)freezeFrame();
};
player.onseeked=()=>{
  if(player.paused)freezeFrame();
  else if(!player.hidden)syncSubtitle(player.currentTime*1000,true);
};
function positionMs(){
  return player.hidden || scrubbing ? previewAt : Math.round(player.currentTime*1000);
}
function seekTo(ms,repeat=false){
  scrubbing=false;
  if(player.hidden || ms>=job.duration){
    showFrame(ms,null,repeat);
    syncSubtitle(previewAt,true);
    return;
  }
  updateTime(ms);
  syncSubtitle(previewAt,true);
  player.currentTime=previewAt/1000;
}
seek.oninput=()=>{scrubbing=true;updateTime(+seek.value)};
seek.onchange=()=>seekTo(+seek.value);
seek.onpointercancel=seek.onblur=()=>{if(scrubbing)seekTo(+seek.value)};
action("play",async()=>{
  if(!player.hidden){freezeFrame();return}
  clearTimeout(frameTimer);
  if(previewAt>=job.duration)updateTime(0);
  // Keep the still visible while the decoder seeks to the first playback frame.
  player.hidden=false;
  playbackControls(true);
  const source=base()+"/video";
  if(player.getAttribute("src")!==source)player.src=source;
  try{player.currentTime=previewAt/1000;await player.play()}catch{
    if(player.hidden||player.getAttribute("src")!==source||!player.paused)return;
    showFrame(previewAt);throw Error("This codec supports frame preview. Use the timeline to seek.")
  }
});
player.ontimeupdate=()=>{if(job&&!player.hidden&&!scrubbing)updateTime(player.currentTime*1000)};
function setVolume(percent){
  player.volume=clamp(percent,0,100)/100;
  player.muted=false;
}
$("volume").oninput=()=>setVolume(+$("volume").value);
action("mute",()=>{
  if(!player.volume)setVolume(50);
  else player.muted=!player.muted;
});
player.onvolumechange=()=>{
  const silent=player.muted||!player.volume;
  controlLabel("mute",silent?"Unmute":"Mute","M",silent);
  $("volume").value=silent?0:Math.round(player.volume*100);
};
$("fullscreen").hidden=!document.fullscreenEnabled;
action("fullscreen",async()=>{
  try{
    if(document.fullscreenElement===viewer)await document.exitFullscreen();
    else await viewer.requestFullscreen();
  }catch{report(Error("Full screen is unavailable in this window."))}
});
document.addEventListener("fullscreenchange",()=>{
  const full=document.fullscreenElement===viewer;
  controlLabel("fullscreen",full?"Exit full screen":"Full screen","F",full);
});
action("shortcuts",()=>modal("Keyboard shortcuts","shortcutPane"));

function adjacentSubtitle(direction,repeat){
  const current=filtered.findIndex(r=>r.id===selectedLine);
  const ms=positionMs();
  const index=current>=0 && player.hidden ? current+direction :
    direction>0 ? filtered.findIndex(r=>r.start>ms) : filtered.findLastIndex(r=>r.start<ms);
  const row=filtered[index];
  if(!row)return;
  if(index>=rendered)appendRows(index+1);
  showFrame(comparing?Math.floor((row.start+row.lines.at(-1).end)/2):row.start,row.id,repeat);
  $("line-"+row.id)?.scrollIntoView({block:"nearest"});
}
document.addEventListener("keydown",ev=>{
  if(ev.defaultPrevented||ev.isComposing||ev.ctrlKey||ev.metaKey||ev.altKey||
     $("dialog").open||drag||scrubbing||changingLines||deciding)return;
  const target=ev.target;
  if(target.isContentEditable||target.closest?.("input:not(#seek):not(#volume),textarea,select,[role=textbox]"))return;
  const key=ev.key.toLowerCase();
  if(target===$("volume")&&key.startsWith("arrow"))return;
  if(key==="?"){ev.preventDefault();if(!ev.repeat)$("shortcuts").click();return}
  if(!job)return;
  const horizontal=key==="arrowleft"||key==="arrowright";
  if(ev.shiftKey&&!horizontal)return;
  if(key===" "&&target.closest?.("button,a,summary,[role=button]"))return;
  if(horizontal||key==="j"||key==="l"){
    const step=horizontal?(ev.shiftKey?1000:5000):10000;
    seekTo(positionMs()+(key==="arrowleft"||key==="j"?-step:step),ev.repeat);
  }else if(key==="arrowup"||key==="arrowdown"){
    if(!player.muted||key==="arrowup"){
      const volume=player.muted?0:Math.round(player.volume*100);
      setVolume(volume+(key==="arrowup"?5:-5));
    }
  }else if((key==="["||key==="]")&&!$("reviewPanel").hidden){
    adjacentSubtitle(key==="["?-1:1,ev.repeat);
  }else{
    const id={" ":"play",k:"play",m:"mute",f:"fullscreen"}[key];
    if(!id||$(id).hidden)return;
    if(!ev.repeat)$(id).click();
  }
  ev.preventDefault();
});
const regionKey="frameletter.customRegion";
const draftKey=id=>"frameletter.setup."+id;
function stored(key){
  try{return JSON.parse(localStorage.getItem(key))}catch{return null}
}
function remember(key,value){
  try{
    if(value===null)localStorage.removeItem(key);
    else localStorage.setItem(key,JSON.stringify(value));
  }catch{} // Keep setup usable if browser storage is full.
}
function saveDraft(){
  if(!job||job.state==="running")return;
  remember(draftKey(job.id),{region,preset:$("preset").value,start:$("ocrStart").value,end:$("ocrEnd").value,lang:$("lang").value});
}
function validBox(box){
  if(!Array.isArray(box)||box.length!==4||!box.every(Number.isFinite))return false;
  const [x,y,w,h]=box;
  return x>=0 && y>=0 && w>=.025 && h>=.025 && x+w<=1.00001 && y+h<=1.00001;
}
let scan=null, detection=null;
function clearDetection(){
  if(scan)scan.stale=true;
  detection=null;
  $("regionResult").hidden=true;
}
function showDetection(message){
  $("regionResult").hidden=false;
  $("detectionMessage").textContent=message;
  $("regionActions").hidden=!detection;
  $("nextSample").hidden=!detection||detection.examples.length<2;
}
async function detectRegion(){
  if(!job||scan||drag||pending||job.state==="running"||reviewingCopy()||!validateRange(true))return;
  freezeFrame();
  const id=job.id,previous={region:region.slice(),preset:$("preset").value,ms:previewAt};
  const request={lang:$("lang").value,ocr_start:startTime(),ocr_end:cutoffTime()};
  scan={id,stale:false};
  detection=null;
  showDetection("Looking for changing text across the selected time range…");
  state();
  try{
    const result=await api(base()+"/detect-region",request);
    if(scan.stale||job.id!==id||drag||job.state==="running"||$("setupPanel").hidden)return;
    if(!validBox(result.region)){
      showDetection("No consistent subtitles found. Your box is unchanged. Check the language and time range or draw a box.");
      return;
    }
    // Store the detection only in this video's draft. A manual resize still
    // updates the reusable custom box through applyRegion's normal save path.
    applyRegion(result.region,"custom",false);
    detection={...result,previous,index:0};
    saveDraft();
    if(player.hidden && previous.ms===previewAt)showFrame(result.examples[0]);
    showDetection("Subtitle row found in "+result.hits+" of "+result.sampled+" sampled frames. Check the fit before extracting.");
  }catch(error){
    if(!scan.stale&&job?.id===id)showDetection(error.message);
  }finally{
    scan=null;
    if(job)state();
  }
}
action("detectRegion",detectRegion);
action("nextSample",()=>{
  if(!detection)return;
  detection.index=(detection.index+1)%detection.examples.length;
  showFrame(detection.examples[detection.index]);
});
action("undoDetection",()=>{
  if(!detection)return;
  const {region:box,preset,ms}=detection.previous;
  applyRegion(box,preset,false);
  saveDraft();
  showFrame(ms);
});
function applyRegion(box,preset="custom",save=true){
  clearDetection();
  region=box.slice();
  $("preset").value=preset;
  regionBox.classList.toggle("custom",preset==="custom");
  regionHint();
  $("coords").hidden=preset!=="custom";
  overlay();
  if(save && job){
    if(preset==="custom")remember(regionKey,region);
    remember("frameletter.useCustom",preset==="custom");
    saveDraft();
  }
  if(job)state();
}
// Burmese vowel marks can extend all the way to the lower picture edge.
const burmeseBottom=[.03,.70,.94,.30];
function presetBox(name){
  return name==="bottom" && $("lang").value==="mya"?burmeseBottom:presets[name];
}
function restoreRegion(reset=false){
  const draft=reset||job.state==="running"?null:stored(draftKey(job.id));
  const last=job.state==="ready" && !reset && stored("frameletter.useCustom") && stored(regionKey);
  if(validBox(draft?.region) && (draft.preset==="custom"||Object.hasOwn(presets,draft.preset))){
    applyRegion(job.state==="ready" && draft.preset==="bottom"?presetBox("bottom"):draft.region,draft.preset,false);
  }else if(validBox(last)){
    applyRegion(last,"custom",false);
  }else{
    const matches=box=>box.every((v,i)=>v===job.region[i]);
    const preset=matches(burmeseBottom)?"bottom":Object.keys(presets).find(k=>matches(presets[k]));
    const box=job.state==="ready" && preset==="bottom"?presetBox(preset):job.region;
    applyRegion(box,preset||"custom",reset);
  }
}
$("preset").onchange=()=>{
  freezeFrame();
  const preset=$("preset").value;
  const last=stored(regionKey);
  applyRegion(presetBox(preset)||(validBox(last)?last:region),preset);
};
action("resetRegion",()=>{freezeFrame();restoreRegion(true)});
function clamp(n,min,max){return Math.max(min,Math.min(max,n))}
coords.forEach((id,i)=>$(id).onchange=()=>{
  freezeFrame();
  const value=$(id).valueAsNumber/100;
  if(!Number.isFinite(value)){overlay();return}
  const next=region.slice();
  if(i<2){
    next[i]=clamp(value,0,.975);
    next[i+2]=Math.min(next[i+2],1-next[i]);
  }else{
    next[i]=clamp(value,.025,1-next[i-2]);
  }
  applyRegion(next);
});
function point(ev,inside){
  const r=$("picture").getBoundingClientRect();
  const x=(ev.clientX-r.left)/r.width,y=(ev.clientY-r.top)/r.height;
  return inside?[clamp(x,0,1),clamp(y,0,1)]:[x,y];
}
function cancelDrag(){
  if(!drag)return;
  region=drag.previous;
  endDrag();
  overlay();
}
const monitor=$("monitor");
function endDrag(){
  const id=drag.id;
  drag=null;
  monitor.classList.remove("drawing");
  monitor.style.cursor="";
  if(monitor.hasPointerCapture(id))monitor.releasePointerCapture(id);
}
document.addEventListener("keydown",ev=>{
  if(ev.key==="Escape" && drag)cancelDrag();
});
monitor.onpointerdown=ev=>{
  if(!job||job.state==="running"||pending||!player.hidden||$("picture").hidden||drag||ev.button!==0)return;
  ev.preventDefault();
  const edge=ev.target.dataset.edge;
  if(scan)clearDetection();
  const mode=ev.shiftKey?"draw":edge||(ev.target===regionBox?"move":"draw");
  drag={id:ev.pointerId,start:point(ev,mode==="draw"),previous:region,mode};
  monitor.classList.add("drawing");
  monitor.style.cursor=mode==="draw"?"crosshair":mode==="move"?"move":mode+"-resize";
  monitor.setPointerCapture(ev.pointerId);
};
function dragBox(ev){
  const {mode,previous:[left,top,w,h]}=drag;
  const [x,y]=point(ev,mode==="draw"),[sx,sy]=drag.start;
  const dx=x-sx,dy=y-sy;
  if(mode==="move")return [clamp(left+dx,0,1-w),clamp(top+dy,0,1-h),w,h];
  if(mode!=="draw"){
    const right=left+w,bottom=top+h;
    const l=mode.includes("w")?clamp(left+dx,0,right-.025):left;
    const t=mode.includes("n")?clamp(top+dy,0,bottom-.025):top;
    const r=mode.includes("e")?clamp(right+dx,left+.025,1):right;
    const b=mode.includes("s")?clamp(bottom+dy,top+.025,1):bottom;
    return [l,t,Math.max(.025,r-l),Math.max(.025,b-t)];
  }
  const width=Math.abs(x-sx),height=Math.abs(y-sy);
  if(Math.min(width,height)<.025)return null;
  return [Math.min(x,sx),Math.min(y,sy),width,height];
}
monitor.onpointermove=ev=>{
  if(drag?.id!==ev.pointerId)return;
  region=dragBox(ev)||drag.previous;
  overlay();
};
monitor.onpointerup=ev=>{
  if(drag?.id!==ev.pointerId)return;
  const box=dragBox(ev);
  if(!box){cancelDrag();return}
  endDrag();
  applyRegion(box);
  setView(false);
};
monitor.onlostpointercapture=monitor.onpointercancel=ev=>{
  if(drag?.id===ev.pointerId)cancelDrag();
};
function readTimestamp(id){
  const text=$(id).value.trim();
  if(!text)return null;
  const m=/^(?:(\d+):)?(\d+):([0-5]\d)(?:[.,](\d{1,3}))?$/.exec(text);
  if(!m || (m[1]!==undefined && +m[2]>59))return NaN;
  const ms=((+(m[1]||0)*60 + +m[2])*60 + +m[3])*1000 + +(m[4]||"").padEnd(3,"0");
  return ms;
}
function startTime(){return readTimestamp("ocrStart")??0}
function cutoffTime(){
  const end=readTimestamp("ocrEnd");
  return end===job.duration?null:end;
}
function validateRange(focus=false){
  const start=startTime(),end=cutoffTime()??job.duration;
  const badStart=Number.isNaN(start)||start>=job.duration;
  const badEnd=Number.isNaN(end)||end<=0||end>job.duration;
  const reversed=!badStart&&!badEnd&&start>=end;
  const error=Number.isNaN(start)||Number.isNaN(end)?"Use MM:SS or HH:MM:SS, optionally with milliseconds.":
    badStart?"Start before the video ends at "+clock(job.duration,true)+".":
    badEnd?"Choose a stop time after zero and up to "+clock(job.duration,true)+".":
    reversed?"Start time must be earlier than stop time.":"";
  $("endError").textContent=error;
  $("ocrStart").setAttribute("aria-invalid",String(badStart||reversed));
  $("ocrEnd").setAttribute("aria-invalid",String(badEnd||reversed));
  if(error && focus)$(badStart?"ocrStart":"ocrEnd").focus();
  return !error;
}
function rangeChanged(){
  clearDetection();validateRange();saveDraft();state();
}
for(const [input,button] of [["ocrStart","useStartTime"],["ocrEnd","useTime"]]){
  $(input).oninput=()=>{
    clearDetection();
    if($("endError").textContent)validateRange();
    saveDraft();state();
  };
  $(input).onblur=()=>validateRange();
  action(button,()=>{freezeFrame();$(input).value=clock(previewAt,true);rangeChanged()});
}
action("fullVideo",()=>{$("ocrStart").value=$("ocrEnd").value="";rangeChanged()});
function rangeLabel(j){
  if(j.ocr_start)return " · OCR from "+clock(j.ocr_start,true)+(j.ocr_end?" to "+clock(j.ocr_end,true):"");
  return j.ocr_end?" · OCR to "+clock(j.ocr_end,true):"";
}
function needsNewRun(){
  return job.state==="complete" ||
    (job.state==="paused" && (startTime()!==(job.ocr_start??0) || cutoffTime()!==(job.ocr_end??null) ||
      region.some((v,i)=>Math.abs(v-job.region[i])>1e-8)));
}
function defaultReader(lang){
  const data=$("localOption").dataset;
  return lang==="mya"?data.burmese:lang.startsWith("chi_")?data.chinese:data.english;
}
$("mode").onchange=()=>{
  const mode=$("mode").value;
  $("cloud").hidden=!["assist","gemini"].includes(mode);
  $("burmeseHelp").hidden=$("lang").value!=="mya" ||
    !(mode==="burvision" || (mode==="local" && defaultReader("mya")!=="Tesseract"));
};
$("lang").onchange=event=>{
  if(event && job){
    if($("preset").value==="bottom")applyRegion(presetBox("bottom"),"bottom",false);
    clearDetection();
    saveDraft();
    state();
  }
  const lang=$("lang").value, reader=defaultReader(lang);
  $("localOption").textContent="Local OCR · "+reader;
  for(const [id,show] of [["englishV4",lang==="eng"],["burvision",lang==="mya"],
    ["legacyLocal",(lang.startsWith("chi_")||lang==="mya") && reader!=="Tesseract"]]){
    const option=$(id);
    if(!option)continue;
    if(!show && option.selected)$("mode").value="local";
    option.hidden=option.disabled=!show;
  }
  $("mode").onchange();
};
function setView(review){
  cancelDrag();
  document.body.classList.toggle("reviewing",review);
  if(review && scan)clearDetection();
  $("setupPanel").hidden=review;
  $("reviewPanel").hidden=!review;
  $("setupView").setAttribute("aria-pressed",String(!review));
  $("reviewView").setAttribute("aria-pressed",String(review));
  fit();
  startFollowing();
}
action("setupView",()=>setView(false));
action("reviewView",()=>setView(true));
const lowReading=r=>r.score<80 && !r.reviewed;
const reviewingCopy=()=>job.review && job.state!=="complete";
const reviewer=provider=>provider==="codex"?"Local Codex":provider==="agy"?"AGY":"Gemini";
function updateCountdown(){
  if(!job?.retry || job.state!=="running")return;
  const seconds=Math.max(0,Math.ceil((job.retry.until-Date.now())/1000));
  $("retryTimer").textContent=seconds?"in "+seconds+"s":"now…";
}
setInterval(updateCountdown,500);
function state(){
  const running=job.state==="running",ready=job.state==="ready",rerun=needsNewRun();
  if(!ready && job.mode==="local" && !job.review && job.state!=="complete" && job.local_reader!=="Tesseract" && $("mode").value==="local"){
    const option=$("localOption");
    const next=defaultReader(job.lang);
    option.textContent=rerun?"Local OCR · "+next:job.local_reader?"Local OCR · "+job.local_reader:"Local OCR";
  }
  const review=job.review,active=reviewingCopy();
  ["lang","mode","budget"].forEach(id=>$(id).disabled=pending||(!ready&&job.state!=="complete"));
  ["preset","resetRegion",...coords,"ocrStart","useStartTime","ocrEnd","useTime","fullVideo"].forEach(id=>$(id).disabled=running||pending);
  $("cutoff").hidden=!!active;
  monitor.classList.toggle("selectable",!running&&!pending);
  $("regionTools").hidden=running;
  const scanning=scan?.id===job.id;
  $("detectRegion").disabled=!!scan||pending||running||!!active;
  $("detectRegion").setAttribute("aria-busy",String(scanning));
  $("detectLabel").textContent=scanning?"Scanning…":"Auto-detect";
  $("run").disabled=pending||!!active||(scanning&&!scan.stale);
  $("run").textContent=running?"Pause extraction":rerun?"Extract again →":ready?"Start extraction →":"Resume extraction →";
  $("runHint").textContent=running?"Pause to change the region or time range.":rerun?"A new run keeps the previous one in Library.":ready?"The original video stays on this laptop.":"Continues from the last saved section.";
  $("progress").hidden=ready||(job.state==="complete"&&!job.notice&&job.mode==="local");
  $("meter").hidden=job.state==="complete";
  const start=job.ocr_start??0,end=job.ocr_end??job.duration;
  const elapsed=Math.max(0,job.pos-start),total=end-start;
  $("meter").value=100*elapsed/total;
  $("status").textContent=job.state+(!review&&job.fps?" · "+job.fps+" FPS":"")+" · "+clock(elapsed)+" / "+clock(total)+(job.notice?" · "+job.notice:"");
  $("apiCount").hidden=!review && job.mode==="local";
  $("apiCount").textContent=(review?.provider==="codex"?"Codex requests ":review?.provider==="agy"?"AGY requests ":"API requests ")+job.calls+(review?"":" / "+job.budget)+
    " · "+job.retries+(job.retries===1?" retry":" retries");
  $("retryInfo").hidden=!running||!job.retry;
  if(running && job.retry){
    const label=job.retry.reason+" · Retry "+job.retry.attempt+" of "+job.retry.limit;
    if($("retryReason").textContent!==label)$("retryReason").textContent=label;
    updateCountdown();
  }
  $("reviewtools").hidden=false;$("add").disabled=running||!!active||changingLines;
  $("add").hidden=comparing||selecting;
  const trigger=$("geminiReview");
  trigger.hidden=selecting||(!active && (job.state!=="complete"||(!entries.length&&!suggestions.size)));
  trigger.disabled=pending||deciding||changingLines;
  trigger.textContent=active?(running?"Pause review":"Resume review"):suggestions.size?
    (comparing?"All subtitles":"Suggestions ("+suggestions.size+")"):"AI review";
  $("search").placeholder=comparing?"Search suggestions…":"Search subtitles…";
  $("suggestionHint").hidden=!suggestions.size;
  $("suggestionHint").textContent=suggestions.size+(suggestions.size===1?" suggestion pending":" suggestions pending")+
    " · Exports include only approved changes.";
  if(review){
    if(active){
      $("run").textContent=reviewer(review.provider)+" review "+job.state;
      $("runHint").textContent="Manage this review on the Subtitle review tab.";
    }
    $("progress").hidden=false;
    $("meter").value=review.total?100*review.done/review.total:100;
    $("meter").setAttribute("aria-label",reviewer(review.provider)+" review progress");
    if(active && review.analyzing){
      const percent=Math.max(0,Math.min(100,Math.round(100*((review.analysis_pos??start)-start)/total)));
      $("meter").value=percent;
      $("meter").setAttribute("aria-label","Local Smart review analysis");
      $("status").textContent=(running?"Checking subtitles locally…":"Local analysis paused")+" · "+percent+"%"+(job.notice?" · "+job.notice:"");
      return;
    }
    const cleanup=review.done===review.total && active;
    let phase=cleanup?(running?"Checking duplicates…":"Cleanup paused"):reviewer(review.provider)+" review "+job.state;
    if(active && review.scan_gaps && !cleanup){
      const percent=Math.round(100*((review.gap_pos??start)-start)/total);
      phase+=review.gap_total==null?" · Gap scan "+percent+"%":" · Gap scan complete";
    }
    if(cleanup && review.scan_gaps && (review.gap_total==null || review.merged!=null)){
      const scanning=review.gap_total==null;
      phase=scanning?"Scanning gaps locally":"Checking possible subtitles with "+reviewer(review.provider);
      if(!running)phase+=" (paused)";
      const fraction=scanning?((review.gap_pos??start)-start)/total:review.gap_done/(review.gap_total||1);
      $("meter").value=100*fraction;
      $("meter").setAttribute("aria-label",phase);
      phase+=" · "+(scanning?Math.round(100*fraction)+"%":review.gap_done+"/"+review.gap_total);
    }
    const summary=review.approved===undefined?
      " · "+review.changed+" changed · "+review.removed+" removed"+(review.merged===undefined?"":" · "+review.merged+" duplicates merged"):
      active?"":" · "+review.approved+" approved · "+review.kept+" kept original";
    const gaps=!active && review.scan_gaps?" · "+review.added+(review.added===1?" addition suggested":" additions suggested"):"";
    $("status").textContent=(review.scope==="smart"?"Smart · ":"")+phase+" · "+review.done+"/"+review.total+
      " checked"+gaps+summary+(job.notice?" · "+job.notice:"");
  }else $("meter").setAttribute("aria-label","Extraction progress");
}
async function select(j,ms=0){
  cancelDrag();clearDetection();
  clearSelection();lastDeletion=null;
  job=j;localStorage.setItem("frameletter.last",j.id);entries=[];$("search").value="";
  suggestions.clear();comparing=false;
  viewer.style.setProperty("--video-ratio",j.width/j.height);
  document.body.classList.add("loaded");
  $("views").hidden=false;
  setView(j.state==="complete"||!!j.review);
  draw(true);
  $("message").hidden=true;$("empty").hidden=true;$("format").textContent=j.width+" × "+j.height;
  $("filename").textContent=$("filename").title=j.name;seek.max=j.duration;
  for(const id of ["play","seek","mute","volume","fullscreen"])$(id).disabled=false;
  const draft=j.state==="running"?null:stored(draftKey(j.id));
  $("lang").value=(j.state==="ready" && Array.from($("lang").options).some(o=>o.value===draft?.lang))?draft.lang:j.lang;
  $("mode").value=j.mode;
  if(j.mode==="local" && j.local_reader==="Tesseract" && j.state!=="complete" && j.state!=="ready"){
    $("mode").value="tesseract";
  }
  if(j.lang==="mya" && j.mode==="local" && $("burvision") && j.local_reader===$("burvision").dataset.reader){
    $("mode").value="burvision";
  }
  if(j.lang==="eng" && j.mode==="local" && $("englishV4") && j.local_reader===$("englishV4").dataset.reader){
    $("mode").value="english_v4";
  }
  $("lang").onchange();$("budget").value=j.budget;
  $("ocrStart").value=typeof draft?.start==="string"?draft.start:j.ocr_start?clock(j.ocr_start,true):"";
  $("ocrEnd").value=typeof draft?.end==="string"?draft.end:j.ocr_end?clock(j.ocr_end,true):"";
  validateRange();
  restoreRegion();showFrame(ms);await refreshRows(true);
}
async function refreshRows(openSuggestions=false){
  const id=job.id,{rows,undo}=await api(base()+"/cues?withUndo=1");if(job.id!==id)return;
  lastDeletion=undo;
  clearSelection();
  entries=rows.filter(r=>r.text);
  suggestions.clear();
  if(job.state==="complete"){
    for(const row of rows){
      if(row.proposal==null)continue;
      if(!suggestions.has(row.proposal))suggestions.set(row.proposal,{...row,lines:[]});
      suggestions.get(row.proposal).lines.push(row);
    }
  }
  if(!suggestions.size && comparing)$("search").value="";
  comparing=!!suggestions.size && (openSuggestions||comparing);
  if(openSuggestions && comparing)$("search").value="";
  state();draw(openSuggestions);
  if(openSuggestions && comparing){
    const first=filtered[0];
    showFrame(Math.floor((first.start+first.lines.at(-1).end)/2),first.id);
  }
}
function compareLines(id){
  clearSelection();
  comparing=!comparing;
  $("search").value="";
  state();draw(true);
  if(!comparing)return;
  const row=suggestions.get(id)||filtered[0];
  if(!row)return;
  if(id){
    appendRows(Math.max(rendered,filtered.indexOf(row)+1));
    $("line-"+row.id)?.scrollIntoView({block:"nearest"});
  }
  showFrame(Math.floor((row.start+row.lines.at(-1).end)/2),row.id);
}
async function decide(row,choice){
  if(deciding)return;
  const id=job.id;
  const index=filtered.indexOf(row);
  deciding=true;state();
  try{
    const result=await api(base()+"/suggestions",{proposal:row.proposal,choice});
    if(job.id!==id)return;
    job=result.job;
    await refreshRows();
    if(job.id!==id)return;
    if(!suggestions.size){
      $("message").classList.add("success");
      $("message").textContent="All suggestions handled.";
      $("message").hidden=false;
      $("search").focus();
    }else if(comparing && filtered.length){
      const next=filtered[Math.min(index,filtered.length-1)];
      $("line-"+next.id)?.querySelector(".jump").focus({preventScroll:true});
      showFrame(Math.floor((next.start+next.lines.at(-1).end)/2),next.id);
    }
  }catch(err){report(err)}
  finally{deciding=false;state()}
}
// Mark the changed span, preserving punctuation, spaces and Unicode characters.
function markChange(el,value,other){
  const line=Array.from(value),peer=Array.from(other);
  let left=0,right=0;
  while(left<line.length && line[left]===peer[left])left++;
  while(right<Math.min(line.length,peer.length)-left && line.at(-1-right)===peer.at(-1-right))right++;
  const end=line.length-right;
  if(left===end){el.textContent=value;return}
  const mark=document.createElement("mark");
  mark.textContent=line.slice(left,end).join("");
  el.append(line.slice(0,left).join(""),mark,line.slice(end).join(""));
}
function suggestionRow(row,r){
  row.classList.add("proposal");
  const merge=r.lines.length>1,add=!r.text,remove=!r.draft;
  const normalizedPunctuation=value=>value.replace(/[！？，：；]/g,c=>c.normalize("NFKC"));
  const widthOnly=normalizedPunctuation(r.text)===normalizedPunctuation(r.draft);
  const label=merge?"Merge "+r.lines.length+" lines":add?"Add line":remove?"Remove line":
    widthOnly?"Punctuation width only":"Text change";
  const heading=document.createElement("strong");
  heading.textContent=label;
  const preview=button(clock(r.start,true),()=>showFrame(Math.floor((r.start+r.lines.at(-1).end)/2),r.id));
  preview.className="jump";
  const pair=document.createElement("div");pair.className="proposal-heading";
  pair.append(preview,heading);row.append(pair);
  const original=r.lines.map(x=>x.text).join("\n");
  for(const [title,value,other] of [["Current",original||"No subtitle",r.draft],
                                    ["Suggested",r.draft||"Remove this subtitle",original]]){
    const block=document.createElement("div"),name=document.createElement("small"),text=document.createElement("span");
    block.className="reading";
    name.textContent=title;
    if(!merge && !add && !remove)markChange(text,value,other);
    else text.textContent=value;
    block.append(name,text);row.append(block);
  }
  const actions=document.createElement("div");actions.className="line-actions";
  const keep=button(add?"Skip addition":"Keep original",()=>decide(r,"keep"));
  const approve=button(merge?"Approve merge":remove?"Approve removal":"Approve",()=>decide(r,"approve"));
  approve.className=remove?"delete-line":"primary";
  actions.append(keep,approve);row.append(actions);
}
function button(label,fn){const b=document.createElement("button");b.textContent=label;b.onclick=fn;return b}
function clearSelection(){
  selecting=false;checkedLines.clear();selectionAnchor=null;
}
function updateLineTools(){
  const editable=!comparing && job.state!=="running" && !reviewingCopy();
  const toggle=$("selectLines");
  toggle.hidden=!editable||!entries.some(r=>r.proposal==null);
  toggle.disabled=changingLines;
  toggle.textContent=selecting?"Cancel":"Select";
  toggle.setAttribute("aria-pressed",String(selecting));
  $("selectionBar").hidden=!selecting;
  if(selecting){
    const total=filtered.reduce((n,r)=>n+(r.proposal==null),0),count=checkedLines.size;
    $("selectScope").textContent=$("search").value?"All matches ("+total+")":"Select all ("+total+")";
    $("selectAll").checked=total>0&&count===total;
    $("selectAll").indeterminate=count>0&&count<total;
    $("selectAll").disabled=!total||changingLines;
    $("selectedCount").textContent=count+" selected";
    $("deleteSelected").disabled=!count||changingLines;
  }
  $("undoBar").hidden=!editable||selecting||!lastDeletion;
  $("undoDelete").disabled=changingLines;
  const auto=lastDeletion?.id==="cleanup";
  $("undoDelete").title=auto?"Undo OCR cleanup (Ctrl+Z)":"Undo last deletion (Ctrl+Z)";
  const count=lastDeletion?.amount;
  const label=auto?(count===1?"likely OCR artifact removed":"likely OCR artifacts removed"):
    (count===1?"line deleted":"lines deleted");
  $("deletedCount").textContent=lastDeletion?count+" "+label:"";
}
function toggleSelection(){
  if(changingLines)return;
  if(selecting)clearSelection();else selecting=true;
  state();draw();
}
action("selectLines",toggleSelection);
function syncChecks(){
  for(const box of $("rows").querySelectorAll(".line-check input")){
    box.checked=checkedLines.has(Number(box.value));
    box.closest(".entry").classList.toggle("checked",box.checked);
  }
  updateLineTools();
}
$("selectAll").onchange=()=>{
  checkedLines.clear();selectionAnchor=null;
  if($("selectAll").checked)for(const r of filtered)if(r.proposal==null)checkedLines.add(r.id);
  syncChecks();
};
function setLineChecked(r,checked,range){
  const index=filtered.indexOf(r);
  const from=range && selectionAnchor!==null?selectionAnchor:index;
  for(let i=Math.min(index,from);i<=Math.max(index,from);i++){
    const line=filtered[i];
    if(line.proposal!=null)continue;
    if(checked)checkedLines.add(line.id);else checkedLines.delete(line.id);
  }
  selectionAnchor=index;syncChecks();
}
function lineCheckbox(r){
  const label=document.createElement("label"),box=document.createElement("input");
  label.className="line-check";box.type="checkbox";box.value=r.id;
  box.checked=checkedLines.has(r.id);box.disabled=r.proposal!=null;
  box.setAttribute("aria-label","Select subtitle at "+clock(r.start,true));
  if(box.disabled)label.title="Resolve the pending suggestion first.";
  box.onclick=ev=>setLineChecked(r,box.checked,ev.shiftKey);
  label.append(box);return label;
}
function draw(reset=false){
  const query=$("search").value.toLocaleLowerCase();
  const list=comparing?[...suggestions.values()]:entries;
  filtered=query?list.filter(r=>(comparing?[r.draft,...r.lines.map(x=>x.text)].join("\n"):r.text).toLocaleLowerCase().includes(query)):list;
  // Prefix end times bound the overlap search even in long subtitle gaps.
  let lastEnd=0;
  latestEnds=filtered.map(row=>{
    if(comparing){
      for(const line of row.lines)lastEnd=Math.max(lastEnd,line.end);
    }else lastEnd=Math.max(lastEnd,row.end);
    return lastEnd;
  });
  const scrollTop=reset?0:$("rows").scrollTop;
  const limit=reset?batchSize:Math.max(batchSize,rendered);
  rendered=0;
  $("rows").replaceChildren();
  $("count").textContent=entries.length+" "+(entries.length===1?"line":"lines");
  $("rows").hidden=!filtered.length;
  $("blank").hidden=filtered.length>0;
  $("blank").querySelector("strong").textContent=query?"No matching subtitles":job?.state==="complete"?"No subtitles detected":"Your transcript will appear here";
  $("blank").querySelector("small").textContent=query?"Try a different search.":job?.state==="complete"?"Open Setup to adjust the region and extract again.":"Extract a video to review, edit, and export its subtitles.";
  if(!entries.length && lastDeletion && !query){
    $("blank").querySelector("strong").textContent="No subtitles left";
    $("blank").querySelector("small").textContent=lastDeletion.id==="cleanup"?
      "Undo OCR cleanup to inspect the original readings.":"Undo the last deletion or add a new line.";
  }
  $("srt").disabled=$("txt").disabled=!entries.length;
  updateLineTools();
  appendRows(limit);
  $("rows").scrollTop=scrollTop;
  if(!player.hidden)startFollowing();
}
function appendRows(limit){
  const fragment=document.createDocumentFragment();
  for(const r of filtered.slice(rendered,limit)){
    const row=document.createElement("div");row.className="entry";
    row.id="line-"+r.id;
    if(r.id===selectedLine)markCurrent(row,true);
    if(comparing){suggestionRow(row,r);fragment.append(row);continue}
    const jump=button(clock(r.start,true),()=>showFrame(r.start,r.id));jump.className="jump";
    const text=document.createElement("span");text.textContent=r.text;
    if(lowReading(r)){const flag=document.createElement("em");flag.textContent="Check reading";text.append(flag)}
    if(selecting){
      row.classList.add("selectable-line");
      row.classList.toggle("checked",checkedLines.has(r.id));
      const check=lineCheckbox(r);
      row.append(check,jump,text);
      row.onclick=ev=>{
        if(r.proposal==null && !ev.target.closest("label,button") && !changingLines)
          setLineChecked(r,!checkedLines.has(r.id),ev.shiftKey);
      };
      fragment.append(row);continue;
    }
    const actions=document.createElement("div");
    actions.className="line-actions";
    const edit=button("Edit",()=>editLine(r));
    const remove=button("Delete",()=>changeLines({delete:true,ids:[r.id]}));
    remove.className="delete-line";
    remove.setAttribute("aria-label","Delete subtitle at "+clock(r.start,true));
    edit.disabled=remove.disabled=job.state==="running"||!!reviewingCopy()||r.proposal!=null;
    if(suggestions.has(r.proposal))actions.append(button("Compare",()=>compareLines(r.proposal)));
    else actions.append(edit,remove);
    row.append(jump,text,actions);fragment.append(row);
  }
  rendered=Math.min(limit,filtered.length);
  $("rows").append(fragment);
}
$("rows").onscroll=()=>{
  const list=$("rows");
  if(rendered<filtered.length && list.scrollHeight-list.scrollTop<2*list.clientHeight){
    appendRows(rendered+batchSize);
  }
};
$("search").oninput=()=>{
  checkedLines.clear();selectionAnchor=null;draw(true);
};
function modal(title,pane){
  $("dialogTitle").textContent=title;$("dialogError").textContent="";
  for(const id of ["editPane","keyPane","libPane","reviewPane","savedPane","shortcutPane"])$(id).hidden=id!==pane;
  if(!$("dialog").open)$("dialog").showModal();
}
function editLine(r){
  editing=r;const start=r?.start??Math.min(previewAt,job.duration-1);showFrame(start,r?.id);
  $("editFrame").src=base()+"/frame?crop=1&ms="+(r?Math.floor((r.start+r.end)/2):start);
  $("startTime").value=clock(start,true);$("endTime").value=clock(r?.end??Math.min(start+2000,job.duration),true);
  $("editText").value=r?.text||"";$("del").hidden=!r;$("original").hidden=!r;$("ocrText").textContent=r?.original||"";
  modal(r?"Edit subtitle":"Add subtitle","editPane");
}
action("add",()=>editLine(null));
$("editPane").onsubmit=async ev=>{ev.preventDefault();try{
  await api(base()+"/edit",{id:editing?.id,start:millis($("startTime").value),end:millis($("endTime").value),text:$("editText").value});$("dialog").close();await refreshRows();
}catch(e){report(e)}};
async function changeLines(payload){
  if(changingLines)return;
  const jobId=job.id;
  changingLines=true;state();updateLineTools();
  $("rows").inert=true;$("search").disabled=true;
  $("del").disabled=true;
  try{
    await api(base()+"/edit",payload);
    if(job.id!==jobId)return;
    if($("dialog").open && !$("editPane").hidden)$("dialog").close();
    if(payload.ids?.includes(selectedLine))selectedLine=null;
    await refreshRows();
  }catch(error){
    report(error);
  }finally{
    changingLines=false;$("rows").inert=false;$("search").disabled=false;
    $("del").disabled=false;state();updateLineTools();
  }
}
action("del",()=>changeLines({delete:true,ids:[editing.id]}));
action("deleteSelected",()=>changeLines({delete:true,ids:[...checkedLines]}));
action("undoDelete",()=>changeLines({undo:lastDeletion.id}));
document.addEventListener("keydown",ev=>{
  if($("reviewPanel").hidden||$("dialog").open||changingLines||ev.defaultPrevented)return;
  if(ev.key==="Escape" && selecting){toggleSelection();$("selectLines").focus();return}
  if(ev.target.closest?.("input:not([type=checkbox]),textarea,select,[contenteditable]"))return;
  if((ev.ctrlKey||ev.metaKey)&&!ev.altKey&&!ev.shiftKey&&ev.key.toLowerCase()==="z"&&!$("undoBar").hidden){
    ev.preventDefault();if(!ev.repeat)$("undoDelete").click();
  }
});
for(const fmt of ["srt","txt"])action(fmt,()=>{location.href=base()+"/export/"+fmt});
function savedDialog({selection,name,matches}){
  const versions=$("savedVersion"),confirm=$("confirmVideo"),load=$("loadSaved"),fresh=$("freshRun");
  const current=()=>matches[versions.selectedIndex];
  const engine=m=>m.review?reviewer(m.provider)+" review":m.reader||({local:"Local OCR",assist:"Local OCR + Gemini",gemini:"Gemini first"})[m.mode];
  const summary=m=>engine(m)+(m.fps?" · "+m.fps+" FPS":"")+" · "+m.lines+(m.lines===1?" line":" lines")+" · "+m.state+rangeLabel(m);
  $("selectedFile").textContent=name;
  $("versionLabel").hidden=matches.length===1;
  $("savedSummary").hidden=matches.length>1;
  versions.replaceChildren(...matches.map((m,i)=>new Option((i+1)+". "+summary(m),m.id)));
  const enable=()=>{load.disabled=!current().verified&&!confirm.checked};
  confirm.onchange=enable;
  versions.onchange=()=>{
    const m=current();
    $("dialogTitle").textContent=m.verified?"Saved subtitles found":"Possible subtitle match";
    $("savedSummary").textContent=summary(m);
    $("savedLanguage").textContent=Array.from($("lang").options).find(o=>o.value===m.lang)?.textContent||m.lang;
    $("savedName").hidden=name===m.name;
    $("savedName").textContent="Saved as "+m.name;
    $("possibleMatch").hidden=m.verified;
    confirm.checked=false;
    enable();
  };
  async function resolve(choice){
    load.disabled=fresh.disabled=versions.disabled=confirm.disabled=true;
    try{
      const result=await api("/api/open/resolve",{selection,id:current().id,action:choice,confirm:confirm.checked});
      $("dialog").close();
      await select(result.job);
      if(choice==="load")setView(true);
    }finally{
      fresh.disabled=versions.disabled=confirm.disabled=false;
      enable();
    }
  }
  action("loadSaved",()=>resolve("load"));
  action("freshRun",()=>resolve("extract"));
  modal("Saved subtitles found","savedPane");
  versions.onchange();
  (matches.length>1?versions:current().verified?load:confirm).focus();
}
action("open",async()=>{
  const b=$("open");
  b.disabled=true;b.textContent="Opening video…";
  let result;
  try{result=await api("/api/open",{})}
  finally{b.disabled=false;b.textContent="＋  Open video";b.focus()}
  if(result.matches)savedDialog(result);
  else if(result.id){
    await select((await api("/api/jobs")).find(j=>j.id===result.id));
  }
});
async function poll(){
  if(!job)return;
  const id=job.id, list=await api("/api/jobs");if(job.id!==id)return;
  const update=list.find(j=>j.id===id);if(!update)return;
  const changed=job.pos!==update.pos||job.state!==update.state||job.review?.done!==update.review?.done;
  const finished=update.state==="complete"&&job.state!=="complete";
  job=update;state();
  if(finished)setView(true);
  if(changed)await refreshRows(finished);
}
action("geminiReview",async()=>{
  if(pending)return;
  if(suggestions.size){compareLines();return}
  if(job.review && job.state==="running"){
    pending=true;state();
    try{await api(base()+"/pause",{});await poll()}
    finally{pending=false;state()}
    return;
  }
  const id=job.id;
  const settings=await api("/api/settings");
  if(job.id!==id)return;
  const resume=!!reviewingCopy();
  const provider=$("reviewProvider");
  provider.value=resume?(job.review.provider||"gemini"):settings.review_provider;
  provider.disabled=resume;
  const pinned=resume && job.review.done>0;
  const options=()=>cliSettings(settings,provider.value,pinned);
  const language={eng:"english",chi_sim:"chinese",chi_tra:"chinese"}[job.lang];
  const smart=language && Object.fromEntries(["parallel","selective","combine"].map(option=>
    [option,settings["smart_"+language+"_"+option]]));
  const cached=smart&&!resume?await api(base()+"/smart"):null;
  if(job.id!==id)return;
  const counts={low:entries.filter(lowReading).length,all:entries.length,smart:entries.length};
  $("reviewPane").querySelector("fieldset").hidden=resume;
  $("smartOption").hidden=!smart;
  $("smartScope").disabled=!smart;
  $("smartCount").textContent=cached?.lines??"Auto";
  $("lowScope").disabled=!counts.low;
  $("smartScope").checked=!!smart;
  $("lowScope").checked=!smart&&!!counts.low;
  $("allScope").checked=!smart&&!counts.low;
  $("lowCount").textContent=counts.low;
  $("allCount").textContent=counts.all;
  $("scanGaps").checked=resume?!!job.review.scan_gaps:true;
  $("startReview").textContent=resume?"Resume review":"Start review";
  const estimate=()=>{
    const id=provider.value,cli=cliProviders.includes(id);
    const ready=cli||settings.configured;
    $("reviewSettings").textContent=ready?"Settings":"Open Settings";
    $("startReview").hidden=!ready;
    const opts=cli?options():{};
    $("reviewModel").textContent=cli?opts[id+"_model"]+" · "+opts[id+"_effort"]+" reasoning · "+
      opts[id+"_parallel"]+" parallel · "+(opts[id+"_combine"]?"Combined image":"Separate images"):settings.model;
    if(cli && resume && pinned)$("reviewModel").textContent+=" · Original model and reasoning retained.";
    $("dialogError").textContent="";
    const isSmart=resume?job.review.scope==="smart":$("smartScope").checked;
    $("gapOption").hidden=resume||!(isSmart || (cli && job.lang==="eng" && $("allScope").checked));
    const gaps=resume?job.review.scan_gaps:!$("gapOption").hidden && $("scanGaps").checked;
    const combined=gaps && isSmart && (resume?job.review.combine_gaps:smart.combine);
    const scanned=gaps && (resume?job.review.gap_total!=null:isSmart && cached?.gaps!=null);
    const analyzing=isSmart && (resume?job.review.analyzing:cached?.lines==null);
    const remaining=resume?job.review.total-job.review.done:isSmart?cached?.lines??0:counts[$("reviewPane").elements.scope.value];
    const candidates=scanned?(resume?job.review.gap_total-job.review.gap_done-(job.review.buffered_gaps||0):cached.gaps):0;
    const count=remaining+candidates;
    const size=cli?opts[id+"_batch_size"]:settings.batch_size;
    const requests=combined?Math.ceil(count/size):Math.ceil(remaining/size)+Math.ceil(candidates/size);
    const estimate=analyzing?"Frameletter will check the video locally to select lines. The request count depends on what it finds. ":
      requests+(requests===1?" request":" requests")+" for "+count+(count===1?" crop":" crops")+". ";
    $("reviewEstimate").textContent=estimate+(id==="codex"?"OpenAI":"Google")+" receives up to "+
      size+(size===1?" crop":" crops")+" per request. Retries may add requests. "+
      (cli?(id==="codex"?"Your ChatGPT":"Your Antigravity")+" plan limits apply.":
        ready?"API charges may apply.":"Add a Gemini API key in Settings or select another reviewer.");
    if(gaps && !scanned){
      $("reviewEstimate").textContent+=combined?" Gap crops share batches when space allows. More requests may be needed.":
        " Possible missing captions are sent in separate requests.";
    }
  };
  $("reviewPane").onchange=estimate;
  estimate();
  $("reviewPane").onsubmit=async ev=>{
    ev.preventDefault();
    if(pending||id!==job.id||$("startReview").hidden)return;
    const scope=$("reviewPane").elements.scope.value;
    pending=true;$("startReview").disabled=true;state();
    try{
      const selection=resume?{resume:true}:{scope,count:counts[scope],
        ...(scope==="smart"?{smart}:{}),
        scan_gaps:!$("gapOption").hidden && $("scanGaps").checked};
      const cli=cliProviders.includes(provider.value);
      const result=await api(base()+"/review",{...selection,...(cli?options():{}),
        batch_size:cli?settings[provider.value+"_batch_size"]:settings.batch_size,provider:provider.value});
      $("dialog").close();
      if(job.id===id)await select(result.job,previewAt);
    }catch(e){report(e)}
    finally{pending=false;$("startReview").disabled=false;state()}
  };
  modal(resume?"Resume subtitle review":"AI subtitle review","reviewPane");
});
action("cancelReview",()=>$("dialog").close());
let returnToReview=null;
action("reviewSettings",()=>{
  returnToReview={scope:$("reviewPane").elements.scope.value,gaps:$("scanGaps").checked};
  return openSettings($("reviewProvider").value);
});
action("run",async()=>{if(pending||drag)return;
  if(job.state!=="running" && !validateRange(true))return;
  clearDetection();pending=true;state();try{
  if(job.state==="running")await api(base()+"/pause",{});
  else {
    const sourceId=job.id;
    const result=await api(base()+"/start",{region,ocr_start:startTime(),ocr_end:cutoffTime(),rerun:needsNewRun(),lang:$("lang").value,mode:$("mode").value,budget:Number($("budget").value)});
    remember(draftKey(sourceId),null);
    if(job.id!==sourceId)return;
    if(result.job && result.job.id!==sourceId)await select(result.job,previewAt);
  }
  await poll();$("message").hidden=true;
}finally{pending=false;state()}});
async function tick(){try{if(job?.state==="running")await poll()}catch(e){report(e)}finally{setTimeout(tick,job?.review||job?.mode!=="local"?1000:2000)}}
action("library",async()=>{const items=await api("/api/jobs"),box=$("libPane");box.replaceChildren();
  if(!items.length)box.textContent="Opened videos and saved extractions will appear here.";
  const runs=new Map();
  for(const j of items.slice().reverse()){
    j.runNumber=(runs.get(j.name)||0)+1;
    runs.set(j.name,j.runNumber);
  }
  for(const j of items){
    const b=button(j.name,async()=>{try{$("dialog").close();await select(j)}catch(e){report(e)}});
    const detail=document.createElement("small");
    const prefix=runs.get(j.name)>1?"Run "+j.runNumber+" · ":"";
    const label=j.review?reviewer(j.review.provider)+" review · "+({all:"All lines",smart:"Smart review",low:"Low confidence"}[j.review.scope])+
      (j.review.approved!==undefined||j.review.merged===undefined?"":" · "+j.review.merged+" duplicates merged")+" · ":j.mode==="local"?(j.local_reader||"Local OCR")+" · ":"";
    if(j.suggestions && j.state==="complete")b.append(" · "+j.suggestions+" pending");
    detail.textContent=prefix+label+(j.fps?j.fps+" FPS · ":"")+j.state+" · "+clock(j.duration)+rangeLabel(j);
    b.append(detail);
    box.append(b);
  }
  modal("Video library","libPane");
});
action("workspace",()=>window.scrollTo(0,0));
const cliProviders=["codex","agy"];
const cliFields={model:"Model",effort:"Effort",parallel:"Parallel",batch_size:"BatchSize",
  crop_workers:"Workers",combine:"Combine",prefetch:"Prefetch"};
function cliSettings(settings,id,pinned=false){
  const opts={};
  for(const field of Object.keys(cliFields))opts[id+"_"+field]=settings[id+"_"+field];
  if(pinned){
    opts[id+"_model"]=job.review.model;
    opts[id+"_effort"]=job.review.effort||"low";
  }
  return opts;
}
function effortChoices(id,value){
  const model=$(id+"Model").value,effort=$(id+"Effort");
  const supported=JSON.parse($(id+"Settings").dataset.efforts);
  const custom=model==="custom";
  if(id==="codex"){
    $("customModelLabel").hidden=!custom;
    $("codexCustom").disabled=!custom;
  }
  const levels=supported[model]||supported["gpt-6.1-terra"];
  const names={low:"Low",medium:"Medium",high:"High",xhigh:"Extra high",max:"Max",ultra:"Ultra"};
  effort.replaceChildren(...levels.map(k=>new Option(names[k],k)));
  effort.value=levels.includes(value)?value:"low";
}
function setProfile(id,values){
  const select=$(id+"Model");
  select.value=values.model;
  if(id==="codex"){
    $("codexCustom").value=select.value?"":values.model;
    if(!select.value)select.value="custom";
  }
  effortChoices(id,values.effort);
  for(const [key,suffix] of Object.entries(cliFields)){
    if(key==="model"||key==="effort")continue;
    const input=$(id+suffix);
    if(input.type==="checkbox")input.checked=values[key];
    else input.value=values[key];
  }
  $(id+"Prep").open=false;
  $(id+"Status").textContent="Check sign-in without sending images.";
}
function readProfiles(){
  const settings={};
  for(const id of cliProviders){
    for(const [key,suffix] of Object.entries(cliFields)){
      const input=$(id+suffix);
      let value=input.type==="checkbox"?input.checked:input.value;
      if(key==="model"&&value==="custom")value=$("codexCustom").value.trim();
      if(["batch_size","parallel","crop_workers"].includes(key))value=Number(value);
      settings[id+"_"+key]=value;
    }
  }
  return settings;
}
$("defaultReviewer").onchange=()=>{
  const id=$("defaultReviewer").value;
  for(const name of cliProviders)$(name+"Settings").hidden=name!==id;
  $("geminiSettings").hidden=$("forget").hidden=id!=="gemini";
};
for(const id of cliProviders){
  $(id+"Model").onchange=()=>effortChoices(id,$(id+"Effort").value);
  $(id+"Reset").onclick=()=>setProfile(id,JSON.parse($(id+"Settings").dataset.defaults));
  action(id+"Check",async()=>{
    const check=$(id+"Check"),status=$(id+"Status");
    check.disabled=true;status.textContent="Checking sign-in…";
    try{
      await api("/api/"+id+"/check",{});
      status.textContent="Signed in. Model access is checked during review.";
    }catch(e){status.textContent=e.message}
    finally{check.disabled=false}
  });
}
$("keyPane").addEventListener("invalid",ev=>{
  const section=ev.target.closest(".cli-profile,#geminiSettings");
  if(section?.hidden){
    $("defaultReviewer").value=section.id.replace("Settings","");
    $("defaultReviewer").onchange();
  }
},true);
let testTimer, testVersion=0;
const testLanguages=Object.fromEntries(Array.from($("testScope").options)
  .filter(o=>o.value!=="all").map(o=>[o.value,o.textContent]));
function displayPerformance(info){
  const running=info.state==="running";
  const button=$("runTest"),status=$("testStatus"),detail=$("testDetail");
  const workers=n=>n+(n===1?" worker":" workers");
  button.disabled=info.busy;
  $("testScope").disabled=running;
  $("ocrBatchSize").disabled=running;
  button.setAttribute("aria-busy",String(running));
  button.textContent=running?"Testing performance…":"Run performance test";
  $("testResults").hidden=running||!Object.keys(info.recommended).length;
  for(const key of Object.keys(testLanguages)){
    const best=info.recommended[key],scores=info.scores[key];
    $(key+"Pick").textContent=running&&info.profile===key?"Testing…":
      best?best.device.toUpperCase()+" · "+workers(best.workers):"No result yet";
    $(key+"Table").hidden=!best;
    const rows=$(key+"Scores");
    rows.replaceChildren();
    if(!best)continue;
    for(const count of Object.keys(scores.cpu)){
      const row=rows.insertRow(),label=document.createElement("th");
      label.scope="row";label.textContent=count;row.append(label);
      for(const device of ["cpu","gpu"]){
        const cell=row.insertCell();
        cell.textContent=scores[device]?.[count]?.toFixed(1)??"—";
        if(device===best.device&&Number(count)===best.workers)cell.className="best";
      }
    }
  }
  if(running){
    status.textContent="Testing "+testLanguages[info.profile]+(info.device?" · "+info.device.toUpperCase():"")+
      (info.workers?" · "+workers(info.workers):"…");
    detail.textContent="Testing batch limit "+info.test_batch+". Results save automatically. You can close Settings.";
    return;
  }
  status.textContent="Auto recommendations · Batch limit "+info.ocr_batch_size;
  detail.textContent=info.state==="failed"&&info.test_batch===info.ocr_batch_size?"Test failed for "+info.failed.map(k=>testLanguages[k]).join(" and ")+". Any earlier results are still saved.":
    info.busy?"Finish or pause the active task to run a test.":
    Object.keys(info.recommended).length<Object.keys(testLanguages).length?"Run the test to fill in missing results for this batch size. Auto uses one CPU worker until tested.":
    "Uses local samples. Actual video speed may vary.";
}
async function updatePerformance(start=false){
  clearTimeout(testTimer);
  const version=++testVersion;
  $("runTest").disabled=true;
  if(start){
    $("testScope").disabled=true;
    $("ocrBatchSize").disabled=true;
    $("testStatus").textContent="Starting performance test…";
  }
  try{
    const batch=Number($("ocrBatchSize").value);
    const info=await api(start?"/api/performance":"/api/performance?ocr_batch_size="+batch,
      start?{profile:$("testScope").value,ocr_batch_size:batch}:undefined);
    if(version!==testVersion||!$("dialog").open||$("keyPane").hidden)return;
    displayPerformance(info);
    if(info.busy)testTimer=setTimeout(()=>updatePerformance(),info.state==="running"?600:2000);
  }catch(e){
    if(version!==testVersion)return;
    $("testStatus").textContent="Performance test unavailable";
    $("testDetail").textContent=e.message;
    $("runTest").disabled=false;
    $("testScope").disabled=false;
    $("ocrBatchSize").disabled=false;
    $("runTest").textContent="Run performance test";
    $("runTest").setAttribute("aria-busy","false");
  }
}
action("runTest",()=>updatePerformance(true));
$("ocrBatchSize").onchange=()=>{
  $("testResults").hidden=true;
  $("testStatus").textContent="Checking saved results…";
  for(const key of Object.keys(testLanguages))$(key+"Pick").textContent="Checking…";
  updatePerformance();
};
$("dialog").addEventListener("close",()=>{clearTimeout(testTimer);testVersion++});
const smartToggles=Array.from(document.querySelectorAll(".smart-toggle"));
action("smartReset",()=>{for(const input of smartToggles)input.checked=input.defaultChecked});
async function openSettings(provider){
  const s=await api("/api/settings");
  for(const input of smartToggles)input.checked=s[input.id];
  $("extractionFps").value=s.fps;
  $("ocrDevice").value=s.device;
  $("ocrWorkers").value=s.workers;
  $("ocrBatchSize").value=s.ocr_batch_size;
  $("ocrBatchSize").disabled=false;
  $("detectChanges").checked=s.detect_changes;
  $("testScope").value="all";
  $("defaultReviewer").value=provider||s.review_provider;
  $("defaultReviewer").onchange();
  for(const id of cliProviders){
    setProfile(id,Object.fromEntries(Object.keys(cliFields).map(k=>[k,s[id+"_"+k]])));
  }
  $("model").value=s.model;
  $("batchSize").value=s.batch_size;
  $("key").value="";
  $("keyStatus").textContent=s.configured?"A key is configured. Leave blank to keep it.":"No key configured.";
  $("forget").disabled=!s.configured;
  modal("Settings","keyPane");
  $("dialog").scrollTop=0;
  updatePerformance();
}
action("settings",()=>{returnToReview=null;return openSettings()});
async function saveKey(forget){
  await api("/api/settings",{key:$("key").value,model:$("model").value,forget,batch_size:$("batchSize").valueAsNumber,
    ...readProfiles(),
    ...Object.fromEntries(smartToggles.map(input=>[input.id,input.checked])),
    fps:Number($("extractionFps").value),ocr_batch_size:Number($("ocrBatchSize").value),
    device:$("ocrDevice").value,workers:Number($("ocrWorkers").value),detect_changes:$("detectChanges").checked,
    review_provider:$("defaultReviewer").value});
  $("key").value="";
  $("dialog").close();
  if(returnToReview && !forget){
    const {scope,gaps}=returnToReview;
    returnToReview=null;
    await $("geminiReview").onclick();
    if($("dialog").open && !$("reviewPane").hidden){
      $(scope+"Scope").checked=true;
      $("scanGaps").checked=gaps;
      $("reviewPane").onchange();
    }
  }
}
$("keyPane").onsubmit=async ev=>{ev.preventDefault();try{await saveKey(false)}catch(e){report(e)}};
action("forget",()=>saveKey(true));
(async()=>{try{const jobs=await api("/api/jobs");if(jobs.length)await select(jobs.find(j=>j.id===localStorage.getItem("frameletter.last"))||jobs[0])}catch(e){report(e)}finally{tick()}})();

