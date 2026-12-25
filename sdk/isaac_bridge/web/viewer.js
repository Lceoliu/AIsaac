"use strict";
const $=id=>document.getElementById(id);
const bundle=JSON.parse($('data').textContent);
const ending={clear:"清房",timeout:"超时",death:"死亡",left:"离房",done:"结束"};
const clock=f=>String(Math.floor(f/1800)).padStart(2,"0")+":"+(f%1800/30).toFixed(2).padStart(5,"0");
const uniq=a=>[...new Set(a)].sort((x,y)=>x-y);
let lanes=[],events=[],points=[],duration=0,time=0,split=-1,running=false,t0;
function at(rows,f){
  let l=0,h=rows.length;
  while(l+1<h){const m=(l+h)>>1;if(rows[m].f<=f)l=m;else h=m}
  return l;
}
function stop(){
  running=false;$("play").textContent="▶ 播放";
}
function seek(f){
  time=clamp(f,0,duration);
  $("seek").value=Math.floor(time);
  $("time").textContent=clock(time);
  $("frame").textContent=Math.floor(time)+" f";
  for(const lane of lanes)draw(lane,time);
  timeline();
}
function advance(ts){
  if(!running)return;
  seek(time+(ts-t0)*.03*Number($("speed").value));
  t0=ts;
  if(time>=duration)stop();else requestAnimationFrame(advance);
}
function play(){
  if(running){stop();return}
  if(time>=duration)seek(0);
  running=true;t0=performance.now();$("play").textContent="Ⅱ 暂停";
  requestAnimationFrame(advance);
}
function go(f){stop();seek(f)}
function jump(series,dir){
  const v=dir>0 ? series.find(f=>f>time) : [...series].reverse().find(f=>f<time);
  go(v??(dir>0?duration:0));
}
function timeline(){
  const c=$("timeline"),w=c.clientWidth;
  c.width=2*w;c.height=148;
  const g=c.getContext('2d');g.scale(2,2);
  const x=f=>f/Math.max(1,duration)*(w-2)+1;
  g.font="12px monospace";g.fillStyle="#a5a6ac";
  const marks=clamp(Math.floor(w/140),2,12);
  for(let k=0;k<=marks;k++){
    const f=Math.round(duration*k/marks);
    g.textAlign=k===marks?'right':k===0?'left':'center';
    g.fillText(clock(f),x(f),12)
  }
  for(const {n,trace} of lanes){
    const y=22+26*n;
    g.fillStyle='#282a30';g.fillRect(0,y,w,19);
    for(const [i,r] of trace.rows.entries()){
      const a=x(r.f), b=x(trace.rows[i+1]?.f??r.f);
      g.fillStyle=palette[n];g.globalAlpha=shoot(r.action)===Number($("filter").value) ? .98 : .22;
      g.fillRect(a,y,b-a,19);g.globalAlpha=1;
      if(r.hurt>0||r.damage>0||r.end){
        g.fillStyle=r.hurt>0?'#ff6681':'white';g.fillRect(a-1,y,2,19)
      }
    }
    if(split>=0){g.fillStyle='#ffd794';g.fillRect(x(split)-2,y-2,4,23)}
  }
  g.fillStyle="#fff";g.fillRect(x(time)-1,17,2,55);
  g.beginPath();g.arc(x(time),21,4,0,2*Math.PI);g.fill()
}
function zoom(v){
  camera.zoom=clamp(v,1,3);
  const edge=.5/camera.zoom;
  for(const dim of ["x","y"])camera[dim]=clamp(camera[dim],edge,1-edge);
  $("zoom").textContent=camera.zoom.toFixed(1).replace(".0","")+"×";
  seek(time);
}
function bind(lane){
  const c=lane.canvas;
  const position=e=>{
    const rect=c.getBoundingClientRect(), t=lane.transform;
    return {x:((e.clientX-rect.left)*1200/rect.width-t.left)/t.scale,
            y:((e.clientY-rect.top)*720/rect.height-t.top)/t.scale};
  };
  let drag;
  c.onpointerdown=e=>{if(!lane.transform)return;c.setPointerCapture(e.pointerId);drag=position(e)};
  c.onpointerup=c.onpointercancel=()=>{drag=null};
  c.onpointerleave=()=>{lane.pointer=null;showPoint(lane)};
  c.onpointermove=e=>{
    if(!lane.transform)return;
    lane.pointer=position(e);showPoint(lane);
    if(drag && camera.zoom>1){
      camera.x+=(drag.x-lane.pointer.x)/lane.transform.width;
      camera.y+=(drag.y-lane.pointer.y)/lane.transform.height;
      zoom(camera.zoom);
    }
  };
  c.onwheel=e=>{
    e.preventDefault();
    if(!lane.transform)return;
    const pos=position(e);
    if(camera.zoom===1){
      camera.x=pos.x/lane.transform.width;camera.y=pos.y/lane.transform.height;
    }
    zoom(camera.zoom+(e.deltaY<0 ? .25 : -.25));
  };
  c.ondblclick=()=>zoom(1);
}
function mount(traces){
  if(!traces.length||traces.length>2||traces.some(t=>t.format!=="isaac-room/1"||t.fps!==30||!t.rows.length))
    throw Error("请选择一到两个 isaac-room/1 轨迹");
  if(traces.length===2 && traces[0].case!==traces[1].case)throw Error("无法对齐不同房间的轨迹");
  stop();$('stage').replaceChildren();$('events').replaceChildren();$('notice').textContent="";
  $('title').textContent=traces[0].case||"房间回放";
  $('source').textContent=images.size?"本地素材  /  30 Hz 时钟":"无素材  /  数据标记";
  const markers=[];
  lanes=traces.map((trace,n)=>{
    const node=$("lane").content.firstElementChild.cloneNode(true);
    $("stage").append(node);
    const letter=n?"B":"A";
    node.querySelector("b").textContent=letter;
    node.querySelector("strong").textContent=trace.label||'轨迹 '+letter;
    const last=trace.rows.at(-1), end=node.querySelector('.result');
    end.textContent=(ending[last.end]||"片段末尾")+" "+clock(last.f);
    end.onclick=()=>go(last.f);
    for(const row of trace.rows){
      const event=ending[row.end] || (row.hurt>0?"受伤":row.damage>0?"造成伤害":row.rewind?"回溯":"");
      if(event)markers.push({f:row.f,text:letter+"  "+event,n})
    }
    const lane={trace,node,n,canvas:node.querySelector(".room")};bind(lane);return lane
  });
  split=-1;
  if(traces.length===2){
    const b=traces[1].rows;
    const different=traces[0].rows.find(r=>{
      const s=b[at(b,r.f)];
      return r.action!=null && s.action!=null && r.action!==s.action;
    });
    if(different)split=different.f;
  }
  $("split").hidden=split<0;
  if(split>=0)markers.push({f:split,text:"首次不同指令",n:1});

  for(const m of markers.sort((a,b)=>a.f-b.f)){
    const btn=document.createElement("button");btn.textContent=clock(m.f)+"  "+m.text;
    btn.style.color=palette[m.n];btn.onclick=()=>go(m.f);$("events").append(btn)
  }
  events=uniq(markers.map(m=>m.f));
  points=uniq(traces.flatMap(t=>t.rows.map(r=>r.f)));
  duration=points.at(-1);
  $('seek').max=duration;$('total').textContent='/ '+clock(duration);
  time=split>=0 ? split : 0;
  zoom(1);
}
async function openFiles(files){
  try{
    const traces=await Promise.all([...files].map(async file=>{
      const stream=file.name.endsWith('.gz')?file.stream().pipeThrough(new DecompressionStream('gzip')):file.stream();
      return new Response(stream).json()
    }));
    mount(traces)
  }catch(error){$('notice').textContent=error.message}
}
$('load').onchange=e=>openFiles(e.target.files);
window.ondragover=e=>e.preventDefault();
window.ondrop=e=>{e.preventDefault();openFiles(e.dataTransfer.files)};
$('filter').onchange=timeline;
$('play').onclick=play;
$('next').onclick=()=>jump(points,1);$('back').onclick=()=>jump(points,-1);
$('nextEvent').onclick=()=>jump(events,1);$('prevEvent').onclick=()=>jump(events,-1);
$('seek').oninput=e=>go(Number(e.target.value));$('split').onclick=()=>go(split);
$('zoom').onclick=()=>zoom(camera.zoom>=2?1:camera.zoom+.5);
for(const key of ['path','aim','bounds'])$(key).onchange=()=>seek(time);
window.onresize=timeline;
window.onkeydown=e=>{
  if(e.target.tagName==='SELECT'||e.ctrlKey||e.altKey||e.metaKey)return;
  const fn={ArrowLeft:$('back').onclick,ArrowRight:$('next').onclick,' ':play,
            j:$('prevEvent').onclick,k:$('nextEvent').onclick,Home:()=>go(0),End:()=>go(duration)}[e.key];
  if(fn){e.preventDefault();fn()}
};
Promise.all(Object.entries(bundle.atlas).map(async ([name,url])=>{
  const img=new Image();img.src=url;await img.decode();images.set(name,img)
})).then(()=>mount(bundle.traces)).catch(error=>{$('notice').textContent=error.message;throw error});
