// All geometry is in the engine's canvas coordinate system (40 units per cell).
const kind = ["", "玩家", "泪弹", "敌弹", "激光", "炸弹", "拾取物", "敌人", "刀", "跟班", "效果", "机器"];
const names = {"241:0":"Rage Creep", "3:74":"Mongo Baby", "3:87":"Lil Gurdy"};
const mv = ["停","↑ 上","↗ 右上","→ 右","↘ 右下","↓ 下","↙ 左下","← 左","↖ 左上"];
const fire = ["松开","↑ 上","→ 右","↓ 下","← 左"];
const shoot = a => a==null ? 0 : Math.floor(a/9)%5;
const delta = [[0,0],[0,-1],[1,0],[0,1],[-1,0]];
const palette = ["#71e4c2","#ffca76"];
const images = new Map();
const camera = {zoom:1,x:.5,y:.5};
const clamp=(x,a,b)=>Math.max(a, Math.min(b,x));
const stat=(title,value)=>'<span>'+title+'<b>'+value+'</b></span>';

function draw(lane, time) {
  const {canvas, node, trace, n} = lane;
  const i = at(trace.rows, time), now = trace.rows[i];
  let j=i;
  while(j>0 && trace.rows[j].grid==null) j--;
  const row=trace.rows[j], tone=palette[n], cmd=now.action, shot=shoot(cmd);
  const grid=trace.grids[row.grid], body=row.bodies[0];
  node.querySelector("em").textContent = (now.end ? ending[now.end] : '第 '+i+' 步')+' · '+now.f+' f';
  node.querySelector("small").textContent=now.end ? '停止于 '+clock(now.f) : '采样 '+clock(now.f);
  const ctx=canvas.getContext("2d");
  ctx.resetTransform(); ctx.fillStyle="#100e11"; ctx.fillRect(0,0,1200,720);
  if(!grid || !body) return;
  const width=grid[0].length*40, height=grid.length*40;
  const fit=Math.min(1200/width,720/height), scale=fit*camera.zoom;
  const left=600-width*camera.x*scale, top=360-height*camera.y*scale;
  lane.transform={width,height,scale,left,top}; lane.points=[];
  const floor=clamp(Math.floor((row.stage-1)/2)||0,0,5);
  const art=(key,...args)=>{
    const img=images.get(key);
    if(img) ctx.drawImage(img,...args);
    return !!img;
  };
  ctx.translate(left,top); ctx.scale(scale,scale);
  ctx.imageSmoothingEnabled=false;
  ctx.beginPath();ctx.rect(0,0,width,height);ctx.clip();
  ctx.fillStyle="#332d38";ctx.fillRect(0,0,width,height);
  function tile(name,x,y,rot){
    ctx.save();ctx.translate(x,y);ctx.rotate(rot);art(name,0,0,64,48,-42,-27,84,64);ctx.restore();
  }
  // The source backdrop contains six corner pieces. Mirror the edges to fit this canvas.
  for(const x of [1,-1])for(const y of [1,-1]){
    ctx.save(); ctx.translate(x<0?width:0,y<0?height:0);ctx.scale(x,y);
    art('room'+floor,0,0,222,140,0,0,width/2+.5,height/2+.5);ctx.restore();
  }
  for(let y=0;y<grid.length;y++)for(let x=0;x<grid[y].length;x++){
    const [flags,type]=grid[y][x], X=x*40,Y=y*40;
    if(type===16){tile('door',X+20,Y+20,!y?0:!x?-Math.PI/2:X===width-40?Math.PI/2:Math.PI);continue}
    if(!(flags&1)){if(type!==15){ctx.fillStyle="#100e11";ctx.fillRect(X,Y,40,40)}continue}
    if(flags&32){
      ctx.fillStyle="#260f12";ctx.fillRect(X,Y,40,40);
      art('pit',28,24,24,26,X,Y,40,40);
    }else if(flags&16){
      if(!art('rock'+floor,0,type===3?32:0,32,32,X-3,Y-6,46,46)){
        ctx.fillStyle="#766661";ctx.fillRect(X+1,Y+1,38,38)
      }
    }else if(flags&128){ctx.fillStyle="#b84737";ctx.fillRect(X+3,Y+3,34,34)}
  }
  function line(x,y,x2,y2,w,color){
    ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x2,y2);
    ctx.lineWidth=w;ctx.strokeStyle=color;ctx.stroke();
  }
  function ellipse(x,y,w,h,color){
    ctx.fillStyle=color;ctx.beginPath();ctx.ellipse(x,y,w,h,0,0,2*Math.PI);ctx.fill()
  }
  if($('path').checked)for(let k=i;k>0 && now.f-trace.rows[k-1].f<90;k--){
    const a=trace.rows[k].bodies[0], b=trace.rows[k-1].bodies[0];
    if(a && b) line(a[0],a[1],b[0],b[1],2,tone);
  }
  for(const e of row.entities)if(e[8]===4){
    line(e[3],e[4],e[10],e[11],e[7]*1.75,"#b40000ac");
    line(e[3],e[4],e[10],e[11],e[7],"#ef1718e8");
    line(e[3],e[4],e[10],e[11],3,"#ff6750");
  }
  let unknown=0;
  function inspect(name,x,y,vx,vy,r){
    lane.points.push({name,x,y,vx,vy,r});
    if($('bounds').checked){
      ctx.beginPath();ctx.arc(x,y,Math.max(1,r),0,Math.PI*2);ctx.strokeStyle="#fff8";ctx.lineWidth=1;ctx.stroke();
    }
  }
  for(const e of row.entities){
    const [t,v,sub,x,y,vx,vy,r,k]=e, key=t+':'+v;
    if(k===10)continue; // particle appearance is not in the Gym observation
    inspect((names[key]||kind[k]||'实体')+' '+key+':'+sub,x,y,vx,vy,r);
    if(k===4)continue;
    if(k===2 || k===3){
      const size=clamp(r*2.4,8,42);
      ellipse(x,y,size*.45,size*.19,'#0006');
      if(art(k===2?'tears':'shots',64,k===3?0:v===1?96:32,32,32,x-size*.72,y-size*1.15,size*1.44,size*1.44)) continue;
    }
    if(k===7 || k===9)ellipse(x,y,r*1.15,r*.45,'#0007');
    if(bundle.actors[key]){
      for(const [sheet,sx,sy,w,h,dx,dy] of bundle.actors[key])
        art(sheet,sx,sy,w,h,x+dx*1.45,y+dy*1.45,w*1.45,h*1.45);
      continue;
    }
    if(key==='241:0' && images.has(key)){
      ctx.save();ctx.translate(x,y);ctx.rotate(x>width/2?Math.PI/2:-Math.PI/2);
      art(key,0,0,32,32,-23,-24,46,46);ctx.restore();continue
    }
    if(key==='3:74' && art(key,0,0,32,32,x-20,y-36,40,40))continue;
    const color=k===7?'#ff716d':k===9?'#b0a1df':k===2?'#82cbf4':'#edc287';
    ellipse(x,y-5,r,r,color);
    if(r>8){ctx.fillStyle="#151519";ctx.textAlign="center";ctx.font="bold 10px monospace";ctx.fillText(""+(t===3?v:t),x,y-2)}
    unknown++;
  }
  for(const p of row.bodies){
    const [x,y,vx,vy,r]=p;
    inspect('玩家',x,y,vx,vy,r);
    ellipse(x,y,17,6,'#0009');
    const step=Math.hypot(vx,vy)>0.5?Math.floor(row.f/3)%8:0;
    const face=shot || (Math.abs(vx)>Math.abs(vy)?vx<0?4:2:vy<-1?1:3);
    if(art('isaac',step*16,32,16,16,x-11,y-21,22,22)){
      ctx.save();ctx.translate(x,y);if(face===4)ctx.scale(-1,1);
      art('isaac',face===1?128:face===3?0:64,0,32,32,-24,-52,48,48);ctx.restore();
    }else ellipse(x,y-15,16,16,tone);
    if($('aim').checked && shot){
      const [dx,dy]=delta[shot];
      ctx.save();ctx.translate(x,y-20);ctx.rotate(Math.atan2(dy,dx));
      const length=clamp(dx<0?x-4:dx>0?width-x-4:dy<0?y-24:height-y+16,36,84);
      ctx.lineCap="round";ctx.shadowColor="#140b0b";ctx.shadowBlur=4;
      line(21,0,length,0,3,tone);line(length,0,length-9,-6,3,tone);line(length,0,length-9,6,3,tone);
      ctx.restore()
    }
  }
  const foes=row.entities.filter(e=>e[8]===7).length;
  const extra=['炸弹','主动','卡 / 药','丢弃'].filter((s,k)=>cmd!=null && (Math.floor(cmd/45)&(1<<k)));
  node.querySelector('.stats').innerHTML=stat('移动',cmd==null?'—':mv[cmd%9])+stat('射击',cmd==null?'—':fire[shot])+
    stat('敌人',foes)+stat('泪弹',row.entities.filter(e=>e[8]===2).length)+stat('生命',body[10]?(body[5]+body[6])/2:'—')+
    (extra.length?stat('',extra.join(' · ')):'');
  lane.defaultInfo='玩家 ('+Math.round(body[0])+', '+Math.round(body[1])+')　'+
    (now.damage==null?'':('当步伤害 '+now.damage.toFixed(3)+'　受伤 '+now.hurt.toFixed(2)))+
    (unknown?'　'+unknown+' 个无贴图标记':'');
  showPoint(lane);
}
function showPoint(lane){
  const {pointer:p,points,node}=lane;
  let first, best=Infinity;
  if(p && points)for(const item of points){
    const d=Math.hypot(p.x-item.x,p.y-item.y);
    if(d<best && d<item.r+16){first=item;best=d}
  }
  node.querySelector('.inspect').textContent=first ? first.name+
    '　位置 '+first.x.toFixed(1)+', '+first.y.toFixed(1)+'　速度 '+first.vx.toFixed(1)+', '+first.vy.toFixed(1)+
    '　半径 '+first.r.toFixed(1) : lane.defaultInfo;
}
