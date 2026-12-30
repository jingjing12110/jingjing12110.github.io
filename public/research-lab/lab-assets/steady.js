
const T=THREE,C=document.querySelector('canvas'),R=new T.WebGLRenderer({canvas:C,alpha:true,antialias:true,preserveDrawingBuffer:true}),S=new T.Scene(),cam=new T.OrthographicCamera(-4,4,3,-3,.01,70),V=T.Vector3;
const data=window.modelBytes,end=20+new DataView(data.buffer).getUint32(12,true),g=JSON.parse(new TextDecoder().decode(data.slice(20,end)));
function attr(i){let a=g.accessors[i],b=g.bufferViews[a.bufferView],n=a.type=='SCALAR'?1:3,K={5126:Float32Array,5123:Uint16Array,5125:Uint32Array,5121:Uint8Array}[a.componentType];return new T.BufferAttribute(new K(data.buffer,end+8+(b.byteOffset||0)+(a.byteOffset||0),n*a.count),n)}
function cv(w,h){let a=document.createElement('canvas');a.width=w;a.height=h;return a.getContext('2d')}
let c=cv(2048,1024),gr=c.createLinearGradient(0,0,0,1024);['#fffaf7','#b6c0da','#3a4158','#686e90','#ded6de'].forEach((x,i)=>gr.addColorStop(i/4,x));c.fillStyle=gr;c.fillRect(0,0,2048,1024);c.fillStyle='#fff9ef';for(let x of [70,620,1370,1860])for(let i=0;i<3;i++)c.fillRect(x+i*48,250,43,175);c.fillRect(995,150,275,54);c.fillRect(400,595,600,17);
S.environment=new T.CanvasTexture(c.canvas);S.environment.colorSpace=T.SRGBColorSpace;S.environment.mapping=T.EquirectangularReflectionMapping;
function halo(color,opacity){let a=cv(128,128),d=a.createRadialGradient(64,64,0,64,64,64);d.addColorStop(0,color);d.addColorStop(.36,color+'68');d.addColorStop(1,color+'00');a.fillStyle=d;a.fillRect(0,0,128,128);return {map:new T.CanvasTexture(a.canvas),transparent:true,depthWrite:false,opacity}}
let ao=window.aoBytes,offset=0;let mats=g.materials.map(m=>{let p=m.pbrMetallicRoughness;return new T.MeshPhysicalMaterial({color:new T.Color().fromArray(p.baseColorFactor),metalness:p.metallicFactor??1,roughness:p.roughnessFactor??1,userData:{role:m.name},vertexColors:true,clearcoat:m.name==='Visor'?.18:m.name==='Pearl'?.34:0,clearcoatRoughness:.16,emissive:m.name==='Light'?0x8affff:m.name==='Apricot'?0x712e05:0,envMapIntensity:m.name==='Visor'?.51:.8})});
for(let n of g.nodes){if(n.mesh==null)continue;for(let p of g.meshes[n.mesh].primitives){let a=new T.BufferGeometry();a.setAttribute('position',attr(p.attributes.POSITION));a.setAttribute('normal',attr(p.attributes.NORMAL));a.setIndex(attr(p.indices));let colors=[];for(let j=0;j<a.attributes.position.count;j++){let r=ao[offset++]/255;if(g.materials[p.material].name==='Light')r=1;colors.push(r,r,.86*r+.14)}a.setAttribute('color',new T.Float32BufferAttribute(colors,3));let o=new T.Mesh(a,mats[p.material]);if(n.translation)o.position.fromArray(n.translation);if(n.rotation)o.quaternion.fromArray(n.rotation);if(n.scale)o.scale.fromArray(n.scale);S.add(o);o.name=n.name;o.receiveShadow=true;o.castShadow=n.name.startsWith('Agent')||n.name.startsWith('Casement')||o.position.x>-7.7||o.name.startsWith("Glazing");
if(g.materials[p.material].name==='Visor')o.material.onBeforeCompile=h=>{
 h.vertexShader='varying vec3 localP;\n'+h.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nlocalP=position;');
 h.fragmentShader='varying vec3 localP;\n'+h.fragmentShader.replace('#include <opaque_fragment>',`vec2 d=(vec2(abs(localP.x),localP.y)-vec2(.445,-.027))*vec2(1.,.73);
outgoingLight+=vec3(.055,.39,.46)*exp(-dot(d,d)*77.)*smoothstep(.12,.38,localP.z);
 #include <opaque_fragment>`);
}
}}
R.shadowMap.enabled=true;R.shadowMap.type=T.PCFShadowMap;
function light(col,i,x,y,z){let l=new T.DirectionalLight(col,i);l.position.set(x,y,z);S.add(l);return l}
let sun=light(0xffe4c7,1.53,-12,8.4,3.6);sun.castShadow=true;sun.shadow.mapSize.set(1536,1536);Object.assign(sun.shadow.camera,{left:-12,right:12,top:11,bottom:-11,near:.1,far:36});sun.shadow.camera.updateProjectionMatrix();sun.shadow.normalBias=.014;sun.shadow.bias=-.00016;sun.shadow.radius=8;R.shadowMap.autoUpdate=false;R.shadowMap.needsUpdate=true;
light(0xc5d3ff,.69,5,3,2);light(0xffedff,.84,1,4,-5);S.add(new T.HemisphereLight(0xfffaff,0xffead7,.79));
function floor(m,x,z,w,h,y){let a=new T.Mesh(new T.PlaneGeometry(w,h),m);a.rotation.x=-Math.PI/2;a.position.set(x,y,z);a.receiveShadow=true;S.add(a)}
function map(c){let t=new T.CanvasTexture(c.canvas);t.colorSpace=T.SRGBColorSpace;t.anisotropy=8;return t}
function plane(c,x,y,z,w,h,angle=0){let o=new T.Mesh(new T.PlaneGeometry(w,h),new T.MeshBasicMaterial({map:map(c)}));S.add(o);o.position.set(x,y,z);o.rotation.y=angle;return o}
let seed=42;function rand(){seed=(1664525*seed+1013904223)>>>0;return seed/4294967296}
const exterior=window.readyTextures?.[0]||new Image(),leaves=cv(1500,800);
function branch(x,y,ang,len,n){
 let X=x+len*Math.cos(ang),Y=y+len*Math.sin(ang)
 leaves.strokeStyle='#77613bd4';leaves.lineWidth=n*1.45;leaves.beginPath();leaves.moveTo(x,y);leaves.quadraticCurveTo(x*.4+X*.6,y*.6+Y*.4,X,Y);leaves.stroke()
 if(n<4)for(let j=0;j<18;j++){let u=rand(),v=rand();leaves.save();leaves.translate(x+u*(X-x)+65*v-32,y+u*(Y-y)+81*rand()-40);leaves.rotate(ang+rand()*3-1.5);leaves.fillStyle=['#91af42cb','#bcd74acf','#668e39d2','#ebef77dc'][j%4];leaves.beginPath();leaves.ellipse(0,0,8+14*rand(),5+4*rand(),0,0,7);leaves.fill();leaves.restore()}
 if(n>1)for(let f of [-1,1])branch(X,Y,ang+f*(.23+rand()*.62),len*.69,n-1)
}
branch(1520,610,-2.23,245,5);branch(-50,610,-.6,204,4);branch(755,-75,.47,132,4)
let campus=new T.Texture(),foliage=map(leaves),glint=new T.WebGLRenderTarget(420,288),wc=cam.clone()
campus.colorSpace=T.SRGBColorSpace;campus.anisotropy=8;foliage.anisotropy=6
let pane=new T.Mesh(new T.PlaneGeometry(8.26,4.23),new T.ShaderMaterial({side:T.DoubleSide,uniforms:{field:{value:campus},leaf:{value:foliage},interior:{value:glint.texture},angle:{value:new T.Vector2()},res:{value:new T.Vector2()}},vertexShader:`varying vec2 t;void main(){t=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,fragmentShader:`varying vec2 t;uniform sampler2D field,leaf,interior;uniform vec2 angle,res;
 void main(){vec2 u=(t-.5)*.79+.5;vec3 bg=texture2D(field,u+angle*.058,1.48).rgb;vec4 l=texture2D(leaf,u+angle*.154,1.5);
 vec3 daylight=mix(bg,l.rgb,l.a*.85);daylight=mix(daylight,vec3(1.,.97,.85),.23)*1.22;
 vec2 screen=gl_FragCoord.xy/res;vec4 reflection=texture2D(interior,vec2(1.-screen.x,screen.y));
 gl_FragColor=vec4(mix(daylight,reflection.rgb,reflection.a*(.045+.11*abs(angle.x))),1.);
 #include <colorspace_fragment>
 }`}))
pane.rotation.y=Math.PI/2;pane.position.set(-7.986,2.965,0);S.add(pane)
function windowReflection(){
 let uni=pane.material.uniforms;uni.angle.value.set(Math.cos(a)*1.29-.53,Math.sin(b)*1.7-.52);R.getDrawingBufferSize(uni.res.value)
 wc.copy(cam);wc.position.x=-15.972-cam.position.x;wc.lookAt(-15.972-target.x,target.y,target.z)
 pane.visible=false;R.setRenderTarget(glint);R.render(S,wc);R.setRenderTarget(null);pane.visible=true
}
let studioProbe
exterior.onload=()=>{
 if(studioProbe){
  for(const m of mats)if(m.envMap===studioProbe.texture){m.envMap=null;m.needsUpdate=true}
  // WebGL has discarded the old GPU resources.
 }
 campus.image=exterior;campus.needsUpdate=true;render()
 let rt=studioProbe||new T.WebGLCubeRenderTarget(256,{generateMipmaps:true,minFilter:T.LinearMipmapLinearFilter}),probe=new T.CubeCamera(.09,50,rt)
 studioProbe=rt;probe.position.set(.15,3.26,3.6);let hidden=S.children.filter(o=>o.name.startsWith('Agent'));hidden.forEach(o=>o.visible=false)
 const bg=S.background;S.background=new T.Color(0xebeaff);probe.update(R,S);S.background=bg;hidden.forEach(o=>o.visible=true)
 for(let m of mats)if(['Visor','Titanium','Espresso','Glass','Pearl'].includes(m.userData.role)){m.envMap=rt.texture;m.envMapIntensity=({Visor:.68,Titanium:.97,Espresso:1.28,Glass:.8,Pearl:.5})[m.userData.role];m.needsUpdate=true}
 render()}
if(window.readyTextures)queueMicrotask(exterior.onload);else exterior.src=window.roomURL

let board=cv(1100,530);board.fillStyle='#889ac3';board.fillRect(0,0,1100,530)
for(let i=0;i<23;i++)for(let j=0;j<11;j++){board.fillStyle='#424f71';board.beginPath();board.arc(44+i*46,37+j*46,5,0,7);board.fill()}
plane(board,4.91,3.762,-4.896,4.89,2.34)
let labFont = getComputedStyle(document.body).fontFamily
let fontRevision = 0
function drawLabBlueprint(paper,variant){
 let q=cv(1000,638);q.fillStyle=paper?'#fff6ee':'#1d3551';q.fillRect(0,0,1000,638);q.lineWidth=3;q.strokeStyle=paper?'#dad4cf':'#36506b';q.lineWidth=1.4
 for(let i=0;i<1000;i+=54)q.strokeRect(i,0,54,638);
 for(let i=0;i<638;i+=54)q.strokeRect(0,i,1000,54);
 q.lineWidth=3;q.strokeStyle=paper?'#6b6472':'#c5f4f6'
 function ellipse(x,y,r,h=r){q.beginPath();q.ellipse(x,y,r,h,0,0,7);q.stroke()}
 function jaw(x,y,s,r){q.save();q.translate(x,y);q.rotate(r);q.scale(s,s);q.lineWidth=1.7;
 for(let j=0;j<3;j++){q.translate(-3,-3);q.strokeRect(-68,-289,136,132);ellipse(0,-289,68,18);ellipse(0,-223,43,43);ellipse(0,-223,29,29);q.strokeRect(-46,-312,92,21);q.strokeRect(-132,-156,264,52)
 for(let f of [-1,1]){q.save();q.scale(f,1);q.beginPath();q.moveTo(111,-99);q.bezierCurveTo(211,-28,183,113,99,158);q.lineTo(68,130);q.bezierCurveTo(157,46,144,-20,76,-85);q.closePath();q.stroke();ellipse(98,-108,29);ellipse(98,-108,13);q.restore()}}
 q.lineWidth=1.5;ellipse(0,35,121)
 for(let i=1;i<7;i++){ellipse(0,35,i*17,121);ellipse(0,35,121,i*17)}
 q.restore()}
 if(!paper){
 q.lineWidth=4;ellipse(265,300,176);ellipse(265,300,75,176);ellipse(265,300,176,46)
 q.beginPath();q.moveTo(89,510);q.lineTo(441,510);q.moveTo(89,477);q.lineTo(89,525);q.moveTo(441,477);q.lineTo(441,525);q.stroke()
 q.font='40px '+labFont;q.fillStyle='#cbfaff';q.fillText('Ø 40 mm',185,566)
 ellipse(730,280,176);q.beginPath();q.moveTo(507,340);q.lineTo(564,340);q.arc(730,280,176,2.79,.352,true);q.lineTo(958,340);q.lineTo(958,527);q.lineTo(507,527);q.closePath();q.stroke()
 q.setLineDash([14,12]);q.strokeRect(729,40,1,547);q.strokeRect(489,280,484,1)
 }else if(false){jaw(383,343,1.18,-.66);q.strokeRect(712,34,245,565);jaw(839,211,.56,.15);jaw(839,492,.56,-.3)}
 else variant===0?jaw(494,371,1.19,-.52):variant===1?(()=>{for(let i=0;i<5;i++)ellipse(494,323,203-i*32);q.strokeRect(142,322,710,2);q.strokeRect(492,53,2,550);q.strokeRect(291,119,406,408)})():(()=>{q.translate(490,320);q.rotate(-.59);for(let i=-2;i<=2;i++){ellipse(i*134,0,52,139);ellipse(i*134,0,32,88)}q.strokeRect(-268,-139,536,278);q.strokeRect(-384,0,768,2)})()
 return q}
const dimensionBoard=plane(drawLabBlueprint(false),-2.02,3.21,-4.334,4.088,2.586)
for(let i=0;i<3;i++){let x=[.936,1.692,.996][i],y=[4.129,3.464,2.657][i];plane(drawLabBlueprint(true,i),x,y,-5.135+i*.032,1.367,1.128).rotation.z=i*.076-.055;let pin=new T.Mesh(new T.SphereGeometry(.043),new T.MeshStandardMaterial({color:0xe6b77d}));pin.position.set(x,y+.49,-5+i*.032);S.add(pin)}
let grain=cv(1024,512);grain.fillStyle='#fff7ee';grain.fillRect(0,0,1024,512)
for(let i=0;i<2500;i++){let y=rand()*512;grain.strokeStyle=rand()<.5?'#ae774616':'#ffffff66';grain.beginPath();grain.moveTo(0,y);grain.bezierCurveTo(460,y+rand()*10,681,y-7,1024,y+rand()*9);grain.stroke()}
let wood=map(grain),tiles=cv(2048,1360);tiles.fillStyle='#c9d0df';tiles.fillRect(0,0,2048,1360);
for(let i=0;i<16;i++)for(let j=0;j<10;j++){tiles.strokeStyle='#777f978c';tiles.strokeRect(i*128,j*136,128,136);tiles.strokeStyle='#ffffff';tiles.strokeRect(i*128+1,j*136+1,128,136)}
let tileMap=map(tiles)
for(let o of S.children){if(!o.isMesh)continue;let m=o.material;if(!m.userData.role)continue;
let role=m.userData.role
if(role==='Glass'){m.opacity=.24;m.transparent=true;m.depthWrite=false;o.castShadow=false}
if(role==='Oak'||role==='Tile'){let a=o.geometry.attributes.position,uv=[];for(let i=0;i<a.count;i++)uv.push(.5+a.getX(i)/(role==='Tile'?16.32:6),.5-a.getZ(i)/(role==='Tile'?10.91:2.3));o.geometry.setAttribute('uv',new T.Float32BufferAttribute(uv,2));m.map=role==='Tile'?tileMap:wood;if(role==='Tile')m.color.set(0xf3eeee)}
}
function part(col,x,y,z,w,h,d){let o=new T.Mesh(new T.BoxGeometry(w,h,d),new T.MeshStandardMaterial({color:col,roughness:.35,metalness:.32}));o.position.set(x,y,z);o.castShadow=o.receiveShadow=true;S.add(o);return o}
for(let f of [-1,1]){
 let x=6.238+f*1.31
 part(0xbecbe0,x,2.19,-.853,.163,.399,.294)
 part(0x8994ae,x,2.19,-.693,.084,.128,2.715)
 part(0xa8b5ce,6.238+f*.744,3.352,-.693,.117,.107,2.69)
 part(0x9faec2,3.9+f*.127,1.516,3.93,.245,.112,.165)
 for(let j of [-1,1])part(0xe2e8fc,6.238+f*1.353,3.322,-.693+j*1.353,.19,.18,.19)
}
part(0xdca564,7.147,1.678,-.693,.064,.102,.064)
for(let [x,z,w,d,y] of [[-2.69,-3.55,3.01,1.41,1.266],[-2.02,-4.39,2.7,1.4,1.266],[.603,-4.086,1.72,1.53,1.266],[-.644,-3.637,.91,.91,1.266],[2.29,-4.32,2.01,1.67,1.266],...Array.from({length:4},(_,i)=>[-5.441+i*1.427,i===2?3.76:3.97,1.99,1.92,.882])])floor(new T.MeshBasicMaterial(halo('#422941',.53)),x,z,w,d,y)

wood.wrapS=wood.wrapT=T.RepeatWrapping;
floor(new T.MeshBasicMaterial(halo('#231c59',.5)),0,0,26,19,-.732)
for(let [x,z,w,d] of [[-3.25,3.98,9.74,3.55],[4.87,3.91,6.88,3.68],[6.24,-1.34,5.75,5.45],[-6,-4.22,5,3.62],[1,-3.88,19,4.54],[-7.1,3.7,1.85,1.55]])floor(new T.MeshBasicMaterial(halo('#312040',.5)),x,z,w,d,.009)
//for(let f of [-1,1])floor(new T.MeshBasicMaterial(halo('#201531',.72)),.88+f*.7,2.27+f*.16,.99,1.24,.013)
let fingers=S.children.filter(o=>/^Agent (Tactile|Coupler|Adaptive jaw|Hinge|Bridge)/.test(o.name)||o.name.startsWith('Agent Bearing')&&o.material.userData.role==='Silicone'&&o.position.y<2.6)
let origin=S.getObjectByName('Agent Adaptive jaw'),rot=origin.quaternion.clone().invert(),twin=new T.Group()
twin.position.set(5.826,1.662,3.93);twin.rotation.z=Math.PI;twin.scale.setScalar(.819);S.add(twin)
for(let src of fingers){
 let obj=new T.Mesh(src.geometry,new T.MeshPhysicalMaterial({color:0x6be7dc,emissive:0x187f7d,roughness:.21,transparent:true,opacity:.47,depthWrite:false}))
 obj.position.copy(src.position).sub(origin.position).applyQuaternion(rot);obj.quaternion.copy(rot).multiply(src.quaternion);obj.scale.copy(src.scale)
 let edge=new T.LineSegments(new T.EdgesGeometry(src.geometry,10),new T.LineBasicMaterial({color:0xecfffc,transparent:true,opacity:.84}));obj.add(edge);twin.add(obj)
}
for(let i=0;i<3;i++){
 let col=[0xfffaf6,0xd3b6f7,0x91d9cf][i],count=4*5*7
 let batch=new T.InstancedMesh(new T.CylinderGeometry(.045,.046,.102,10),new T.MeshStandardMaterial({color:col,roughness:.51}),count)
 for(let j=0;j<count;j++){let tmp=new T.Object3D();tmp.position.set(3.105+.634*i+(j%5-2)*.108+(rand()-.5)*.012,1.472+Math.floor(j/35)*.102,-3.937+(Math.floor(j/5)%7-3)*.119);tmp.rotation.set(0,rand()*3,0);tmp.updateMatrix();batch.setMatrixAt(j,tmp.matrix);batch.setColorAt(j,new T.Color(col).lerp(new T.Color(0xffffff),rand()*.38).multiplyScalar(.69+rand()*.42))}
 batch.material.color.set(0xffffff);batch.receiveShadow=true;batch.castShadow=true;S.add(batch)
}
for(let ob of S.children){
 if(!ob.isMesh)continue
 if(ob.name.startsWith('White surround')){ob.material=ob.material.clone();ob.material.emissive.set(0x585353);ob.material.roughness=.35}
 if(ob.name.startsWith('Acrylic')){ob.material=ob.material.clone();ob.material.opacity=.109;ob.material.side=T.FrontSide;ob.material.color.set(0xe3ecff)}
 if(ob.name.startsWith('Agent'))continue
 if(ob.name.startsWith('Lip')||ob.name.startsWith('Edge')){ob.material.emissive.set(0x8f919c)}
}
const curves=twin.children.map(o=>{
 let geom=new T.EdgesGeometry(o.geometry,o.name?22:11),pos=geom.attributes.position;
 o.updateMatrix();let a=[]
 for(let i=0;i<pos.count;i++)a.push(new V().fromBufferAttribute(pos,i).applyMatrix4(o.matrix))
 return a
})
function drawing(paper,i){
 let q=cv(1200,766);q.fillStyle=paper?'#fff8ef':'#203953';q.fillRect(0,0,1200,766)
 q.strokeStyle=paper?'#ece3da':'#375475';q.lineWidth=1
 for(let x=0;x<1200;x+=52)q.strokeRect(x,0,52,766)
 for(let y=0;y<766;y+=52)q.strokeRect(0,y,1200,52)
 q.strokeStyle=paper?'#65617a':'#c6f9fb'
 function round(x,y,w,h=w){q.beginPath();q.ellipse(x,y,w,h,0,0,Math.PI*2);q.stroke()}
 function line(x,y,u,v){q.beginPath();q.moveTo(x,y);q.lineTo(u,v);q.stroke()}
 function project(x,y,size,ang,pitch,yaw,ball){
  q.save();q.translate(x,y);q.rotate(ang)
  let r=new T.Euler(pitch,yaw,0);q.lineWidth=paper?2:1.6
  for(let pts of curves){q.beginPath();for(let h=0;h<pts.length;h++){
   let p=pts[h].clone().applyEuler(r);q[h%2?'lineTo':'moveTo'](p.x*size,-p.y*size)
  }q.stroke()}
  for(let side of [-1,1]){let p=new V(side*.362,-1.089,.043).applyEuler(r);round(p.x*size,-p.y*size,.072*size)}
  if(ball){let p=new V(0,-.851,.043).applyEuler(r);q.translate(p.x*size,-p.y*size);let d=.35*size;q.lineWidth=2.8;round(0,0,d);q.lineWidth=1.15
    for(let j=1;j<=8;j++){round(0,0,d*j/9,d);round(0,0,d,d*j/9)}}
  q.restore()
 }
 if(!paper){project(281,175,429,-.54,.28,-.39,true);q.strokeRect(871,38,295,688);line(871,384,1166,384);project(1018,128,220,0,0,0,false);project(1018,462,197,0,-.16,.25,true)}
 else if(i===0){{q.lineWidth=5; q.strokeRect(366,140,468,107);q.strokeRect(530,34,140,106);round(600,528,175);for(let j of [-1,1]){round(600+177*j,197,32);q.strokeRect(600+177*j-(j<0?54:0),247,54,349)}q.setLineDash([16,8]);line(600,0,600,755);line(260,528,940,528)}}
 else if(i===1){q.lineWidth=4;round(600,388,228);line(185,388,1015,388);line(600,67,600,686);for(let f of [-1,1]){q.beginPath();q.arc(600,388,251,f===1?-.81:Math.PI-.81,f===1?.29:Math.PI+.29);q.stroke();line(600,388,600+f*203,283);round(600+f*203,283,11)}q.setLineDash([12,8]);q.strokeRect(372,98,456,540)}
 else{q.translate(600,385);q.rotate(-.48);q.lineWidth=4;for(let [x,w,h] of [[-390,81,142],[-235,81,142],[-169,102,187],[-91,102,187],[88,55,97],[358,55,97]]){round(x,0,w,h);round(x,0,w*.62,h*.62)}
 for(let f of [-1,1]){for(let [a,b,r] of [[-390,-235,142],[-169,-91,187],[88,358,97]])line(a,f*r,b,f*r);round(-169,f*153,10,15)}q.setLineDash([15,9]);line(-556,0,546,0)}
 return q
}
for(let [i,x,y,z,w,h] of [[-1,-2.02,3.21,-4.334,4.088,2.586],[0,.936,4.129,-5.135,1.367,1.128],[1,1.692,3.464,-5.103,1.367,1.128],[2,.996,2.657,-5.071,1.367,1.128]]){
 let sheet=S.children.find(o=>Math.abs(o.position.x-x)<.001&&Math.abs(o.position.y-y)<.001&&o.material?.isMeshBasicMaterial)
 if(sheet){sheet.material.map.dispose();sheet.material.map=map(drawing(i!==-1,i))}
}
let cup=S.getObjectByName('Coffee');cup.material.roughness=.085;cup.material.clearcoat=1;cup.material.envMapIntensity=1.7

let surfaces=window.readyTextures?.[1]||new Image();if(!window.readyTextures)surfaces.src=window.surfaceURL
surfaces.decode().then(()=>{
 let blur=cv(1024,1024);blur.filter='blur(2px)';blur.drawImage(surfaces,0,0);let tex=map(blur)
 for(let [name,u,v,w,h,front] of [["Counter", 0.004, 0.004, 3.1010000705718994, 1.593999981880188, false], ["Drawer", 0.254, 0.004, 2.683000087738037, 0.8169999718666077, true], ["Counter.001", 0.504, 0.004, 12.140999794006348, 2.184000015258789, false], ["Drawer.001", 0.754, 0.004, 2.8949999809265137, 0.9240000247955322, true], ["Drawer.002", 0.004, 0.129, 2.8949999809265137, 0.9240000247955322, true], ["Drawer.003", 0.254, 0.129, 2.8949999809265137, 0.9240000247955322, true], ["Drawer.004", 0.504, 0.129, 2.8949999809265137, 0.9240000247955322, true], ["Post", 0.754, 0.129, 0.11299999803304672, 3.6600000858306885, true], ["Post.001", 0.004, 0.254, 0.11299999803304672, 3.6600000858306885, true], ["Shelf", 0.254, 0.254, 2.890000104904175, 1.4199999570846558, false], ["Shelf.001", 0.504, 0.254, 2.890000104904175, 1.4199999570846558, false], ["Shelf.002", 0.754, 0.254, 2.890000104904175, 1.4199999570846558, false], ["Display", 0.004, 0.379, 4.260000228881836, 2.7799999713897705, true], ["Stand", 0.254, 0.379, 0.49000000953674316, 0.8999999761581421, true], ["Tool wall", 0.504, 0.379, 5.00600004196167, 2.4590001106262207, true], ["Counter.002", 0.754, 0.379, 5.88100004196167, 1.9049999713897705, false], ["Drawer.005", 0.004, 0.504, 1.8083332777023315, 0.5429999828338623, true], ["Drawer.006", 0.254, 0.504, 1.8083332777023315, 0.5429999828338623, true], ["Drawer.007", 0.504, 0.504, 1.8083332777023315, 0.5429999828338623, true], ["Counter.003", 0.754, 0.504, 3.825000047683716, 1.9509999752044678, false], ["Drawer.008", 0.004, 0.629, 1.694000005722046, 0.5460000038146973, true], ["Drawer.009", 0.254, 0.629, 1.694000005722046, 0.5460000038146973, true], ["Rack", 0.504, 0.629, 3.385999917984009, 1.4529999494552612, false], ["Inset", 0.754, 0.629, 3.1730000972747803, 1.253999948501587, false]]){
  const o=S.getObjectByName(name);if(!o)continue;let geo=o.geometry,p=geo.attributes.position,uv=[];
  for(let j=0;j<p.count;j++)uv.push(u+.242*(.5+p.getX(j)/w),v+.117*(.5+(front?p.getY(j):-p.getZ(j))/h))
  geo.setAttribute('lightingUV',new T.Float32BufferAttribute(uv,2));o.material=o.material.clone()
  o.material.onBeforeCompile=h=>{h.uniforms.atlas2={value:tex};h.vertexShader='attribute vec2 lightingUV; varying vec2 lightPos;\n'+h.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nlightPos=lightingUV;')
  h.fragmentShader='uniform sampler2D atlas2; varying vec2 lightPos;\n'+h.fragmentShader.replace('#include <opaque_fragment>','outgoingLight*=.77+min(vec3(.56),texture2D(atlas2,lightPos).rgb*.88);\n#include <opaque_fragment>')}
 }
 render()
})

let labels=[]
for(let i=0;i<4;i++){
 let q=cv(320,90);q.fillStyle='#192940';q.fillRect(0,0,320,90);q.fillStyle='#b6ffef';q.font='bold 77px '+labFont;q.textAlign='center';q.fillText(['—','92 g','24 g','—'][i],160,72);labels.push(q)
 let display=plane(q,-5.441+i*1.427,.957,4.632,.416,.11);if(i===2)window.scaleMap=display.material.map
}
floor(new T.MeshBasicMaterial(halo('#291d48',.56)),.533,4.159,2.41,2.41,.017)
let a=.298,b=.356,k=1,target=new V(0,2.21,0),extent=10.08;
function render(continuous=false){if(R.getContext().isContextLost())return;window.composeView?.();let w=C.clientWidth,h=C.clientHeight,u=Math.max(extent*.50,extent*h/w)/k;Object.assign(cam,{left:-u*w/h,right:u*w/h,top:u,bottom:-u});cam.position.copy(target).add(new V(25*Math.sin(a)*Math.cos(b),25*Math.sin(b),25*Math.cos(a)*Math.cos(b)));cam.lookAt(target);cam.updateProjectionMatrix();cam.updateMatrixWorld();window.placeTags?.();renderLab(continuous===true)}
const mirror=new T.WebGLRenderTarget(512,320,{generateMipmaps:true,minFilter:T.LinearMipmapLinearFilter}),viewport=new T.Vector2(),bounceCam=cam.clone(),excluded=S.children.filter(o=>o.name==='Floor'||o.name==='Plinth'||o.position.y<0);
function bounce(){
 R.getDrawingBufferSize(viewport);bounceCam.copy(cam);bounceCam.position.y*=-1;bounceCam.lookAt(target.x,-target.y,target.z);
 for(let o of excluded)o.visible=false;
 R.setRenderTarget(mirror);R.render(S,bounceCam);R.setRenderTarget(null);
 for(let o of excluded)o.visible=true
}
for(let o of excluded){
 if(!['Floor','Plinth'].includes(o.name))continue;
 let top=o.name==='Floor',x=8.10,y=5.386,r=.79,c=.055,h=top?.15:.69;
 let sh=new T.Shape();sh.moveTo(-x+r,-y);sh.lineTo(x-r,-y);sh.quadraticCurveTo(x,-y,x,-y+r);sh.lineTo(x,y-.12);sh.quadraticCurveTo(x,y,x-.12,y);sh.lineTo(-x+.12,y);sh.quadraticCurveTo(-x,y,-x,y-.12);sh.lineTo(-x,-y+r);sh.quadraticCurveTo(-x,-y,-x+r,-y);
 let geo=new T.ExtrudeGeometry(sh,{depth:h-2*c,bevelSegments:6,bevelSize:c,bevelThickness:c,curveSegments:14});geo.translate(0,0,c-h/2);geo.rotateX(-Math.PI/2)
 let p=geo.attributes.position,uv=[],colors=[];
 for(let j=0;j<p.count;j++){uv.push(.5+p.getX(j)/16.32,.5-p.getZ(j)/10.91);colors.push(1,1,1)}
 geo.setAttribute('color',new T.Float32BufferAttribute(colors,3));geo.setAttribute('uv',new T.Float32BufferAttribute(uv,2));o.geometry=geo
}

let atlas=window.readyTextures?.[2]||new Image();if(!window.readyTextures)atlas.src=window.atlasURL;
function textureLighting(){
let l=cv(1024,1024);l.filter='blur(2px)';l.drawImage(atlas,0,0);
let data=l.getImageData(0,0,1024,1024),px=data.data;
for(let i=0;i<px.length;i+=4){let j=i/4>>10,bright=px[i]-px[i+2];for(let k=0;k<3;k++)px[i+k]=Math.min(255,67+px[i+k]*.91+Math.max(0,bright)*[.53,.35,.14][k])}
l.putImageData(data,0,0);let lt=map(l)
for(let o of S.children){
 if(!o.isMesh||!(o.name==='Floor'||o.name==='Wall'))continue;
 let floor=o.name==='Floor',a=o.geometry.attributes.position,uv=[];
 for(let i=0;i<a.count;i++)uv.push(.5+a.getX(i)/16.32,floor?(.5-a.getZ(i)/10.91)*.665:.669+.331*(.5+a.getY(i)/5.5))
 o.geometry.setAttribute('sunCoords',new T.Float32BufferAttribute(uv,2));o.material=o.material.clone()
 o.material.onBeforeCompile=h=>{
 h.uniforms.reflectMap={value:floor?mirror.texture:lt};h.uniforms.viewport={value:viewport};h.uniforms.sunAtlas={value:lt};h.vertexShader='attribute vec2 sunCoords;varying vec2 st;\n'+h.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nst=sunCoords;')
 h.fragmentShader='uniform sampler2D reflectMap;uniform vec2 viewport;uniform sampler2D sunAtlas;varying vec2 st;\n'+h.fragmentShader.replace('#include <opaque_fragment>',`vec3 lightField=texture2D(sunAtlas,st).rgb;outgoingLight*=.46+.97*lightField;
 if(st.y<.668){
 outgoingLight*=vec3(1.04,.976,.89);
 vec2 pp=st*vec2(156.,114.);
 float mottling=.5+.24*sin(pp.x+sin(pp.y*1.9))+.19*cos(pp.y*1.13+pp.x*.8)+.07*cos(pp.x*3.-pp.y);
 float beam=smoothstep(.28,.47,lightField.r)*(1.-smoothstep(.26,.57,st.x));
 outgoingLight+=beam*vec3(.13,.065,.009)*(1.-smoothstep(.54,.95,mottling));
 vec3 warm=vec3(1.,.876,.744);
 outgoingLight=mix(outgoingLight,warm,smoothstep(.53,1.32,outgoingLight.r)*.78);
 vec2 p=gl_FragCoord.xy/viewport;p.y=1.-p.y;vec4 reflection=texture2D(reflectMap,p,3.);
 outgoingLight=outgoingLight*(1.-.105*reflection.a)+reflection.rgb*.105;
 }
 #include <opaque_fragment>`)
 };o.material.needsUpdate=true}
render()}
atlas.decode().then(textureLighting);
for(let o of S.children){
 if(!o.isMesh)continue;let m=o.material,role=m.userData.role
 if(['Lime','Sage','Basil'].includes(role)){m.side=T.DoubleSide;m.emissive.copy(m.color).multiplyScalar(.29);m.roughness=.48}
 if(role==='Glass'){m.side=T.DoubleSide;m.opacity=.17;m.roughness=.11;m.clearcoat=1;m.reflectivity=.96;m.onBeforeCompile=h=>{h.fragmentShader=h.fragmentShader.replace('#include <opaque_fragment>',`float fres=pow(1.-abs(dot(normal,normalize(vViewPosition))),3.);diffuseColor.a+=.39*fres;outgoingLight+=vec3(.23,.42,.49)*fres;
 #include <opaque_fragment>`)}}
 if(role==='Titanium'){m.envMapIntensity=1.64;m.roughness=.29;m.metalness=.77}
 if(role==='Tile')m.roughness=.39
 if(role==='Oak'){m.roughness=.51;m.bumpMap=wood;m.bumpScale=.013}
 if(o.name.startsWith('Planter')||o.name==='Mug'){o.material=m.clone();o.material.roughness=.22;o.material.clearcoat=.65}
 if(o.name.startsWith('Agent'))o.castShadow=true
}

const noise=cv(256,256);for(let i=0;i<65536;i++){let w=100+Math.floor(rand()*130);noise.fillStyle='rgb('+w+','+w+','+w+')';noise.fillRect(i%256,i>>8,1,1)}
let bump=map(noise);bump.wrapS=bump.wrapT=T.RepeatWrapping;bump.repeat.set(3,3)
for(let o of S.children){if(!o.isMesh)continue;let m=o.material
 if(['Titanium','Pearl','Silicone','Rubber','Porcelain','Frost'].includes(m.userData.role)){
 let a=o.geometry.attributes.position,uv=[];for(let i=0;i<a.count;i++)uv.push(a.getX(i)+.45*a.getZ(i),a.getY(i)+.32*a.getZ(i))
 o.geometry.setAttribute('uv',new T.Float32BufferAttribute(uv,2));m.bumpMap=bump;m.bumpScale=.00037}
}
for(let x of [-5,0,5])floor(new T.MeshBasicMaterial(halo('#413369',.29)),x,3.48,11,6.63,-.757)
floor(new T.MeshBasicMaterial(halo('#262150',.54)),.22,.05,22,15.6,-.74)
// Reflections are screen-space textures. Refresh on a camera change, seek or cut.
// Preserve the original mirror-pass caster set even when using a cached reflection.
for(const surface of excluded)surface.castShadow=false
const passFrustum=new T.Frustum(),vpMatrix=new T.Matrix4(),paneBox=new T.Box3().setFromObject(pane)
const passPose=new T.Vector3(),passDirection=new T.Quaternion()
let previousDraw=0,meanInterval=16.7
let oldSpan=0,oldTop=0,oldStamp=-1,oldSource=-1,wasInView=false
function renderLab(continuous){
 const stamp=performance.now(),span=cam.right
 vpMatrix.multiplyMatrices(cam.projectionMatrix,cam.matrixWorldInverse)
 passFrustum.setFromProjectionMatrix(vpMatrix)
 const inView=passFrustum.intersectsBox(paneBox)
 const moving=cam.position.distanceToSquared(passPose)>.000002*span*span||
  passDirection.angleTo(cam.quaternion)>.0006||Math.abs(oldSpan-span)>.001*span||Math.abs(oldTop-cam.top)>.001*cam.top
 // At a sustained 30 Hz, leave one main frame between static-camera reflections.
 const gap=stamp-previousDraw
 if(continuous&&gap>5&&gap<80)meanInterval+=.15*(gap-meanInterval)
 previousDraw=stamp
 const cadence=meanInterval>24?46:32
 const refresh=!continuous||moving||stamp-oldStamp>=cadence||Math.abs(window.labTime-oldSource)>.15||inView!==wasInView
 window.cutaway?.()
 R.shadowMap.autoUpdate=false
 R.shadowMap.needsUpdate=true
 if(refresh){
  bounce()
  if(inView)windowReflection()
  else R.getDrawingBufferSize(pane.material.uniforms.res.value)
  passPose.copy(cam.position);passDirection.copy(cam.quaternion)
  oldSpan=span;oldTop=cam.top;oldStamp=stamp;oldSource=window.labTime;wasInView=inView
 }
 R.render(S,cam)
}

onresize=()=>{R.setPixelRatio(Math.min(2,Math.min(1.35,devicePixelRatio)));R.setSize(C.clientWidth,C.clientHeight,false);render()};onresize();
let pending=0;function scheduleView(){if(!pending&&!window.labAnimating?.())pending=requestAnimationFrame(()=>{pending=0;if(!window.labAnimating?.())render()})}
let pts=new Map,dist=()=>Math.hypot(...[0,1].map(i=>[...pts.values()][0][i]-[...pts.values()][1][i]));
function zoom(v){if(window.lensZoom)return window.lensZoom(v);k=Math.min(3,Math.max(.65,k*v));scheduleView()}
C.onwheel=e=>{e.preventDefault();zoom(Math.exp(-e.deltaY*.0014))};
C.onpointerdown=e=>{C.setPointerCapture(e.pointerId);pts.set(e.pointerId,[e.clientX,e.clientY])};
C.onlostpointercapture=C.onpointercancel=C.onpointerup=e=>pts.delete(e.pointerId);
C.onpointermove=e=>{let p=pts.get(e.pointerId);if(!p)return;let d=pts.size===2&&dist();pts.set(e.pointerId,[e.clientX,e.clientY]);if(d)return zoom(dist()/d);window.orbitBy(-(e.clientX-p[0])*.007,(e.clientY-p[1])*.009);scheduleView()};
document.querySelectorAll('nav button').forEach((x,i)=>x.onclick=()=>{if(i<8){document.querySelectorAll("nav button").forEach((el,j)=>el.classList.toggle("selected",i===j));document.querySelector("header").hidden=i!==0}if(i>7)return zoom(i===8?.83:1.2);a=[.298,.18,-1.03,-.24,.108,-.51,-.32,1.214][i];b=[.356,.236,.94,1.02,.23,.45,.48,.177][i];k=1;extent=[10.08,5.28,4.8,5.32,4.95,4.2,4.42,5.77][i];target.set(...[[0,2.21,0],[.41,2.21,2.27],[-2.34,2.22,-3.2],[5.25,2.04,-1.32],[-5.756,2.54,-4.01],[4.54,2.03,3.46],[-2.48,1.13,3.87],[-7.57,2.84,.16]][i]);render()})
;(()=>{
const pi=Math.PI,H=pi/2,vec=(...p)=>new V(...p),Q=T.Quaternion, group=(parent,pos=vec())=>{let o=new T.Group;parent.add(o);o.position.copy(pos);return o}
const bot=window.bot=group(S,vec(.94,0,2.25));bot.name='Agent base';bot.rotation.y=-.22
const agents=S.children.filter(o=>o.isMesh&&o.name.startsWith('Agent '))
for(let o of agents)bot.attach(o)
const get=n=>agents.find(o=>o.name==='Agent '+n),at=n=>get(n).position.clone()
const head=group(bot,at('Crown'));head.quaternion.copy(get('Crown').quaternion)
const wheel=[group(bot,at('Drive')),group(bot,at('Drive.005'))]
const ball=get('Bearing.006'),work=vec(-2.587,1.4415,3.76)
const tool=group(bot,at('Adaptive jaw'));tool.quaternion.copy(get('Adaptive jaw').quaternion)
const jaw=[-1,1].map(f=>group(tool,vec(f*.2515,-.108,.0435)))
const palm=group(bot,at('Wrist'))
let fold=0;function arm(side,i){
 const [A,B,C]=[i,i+1,i+2].map(j=>at('Bearing.00'+j)),upper=group(bot,A),lower=group(bot,B),joint=group(bot,C)
 const u=B.clone().sub(A),v=C.clone().sub(B),l=u.length(),m=v.length();u.normalize();v.normalize()
 return {upper,lower,joint,A,move(x,y,z){
 const W=vec(x,y,z),axis=W.clone().sub(A),d=axis.length();axis.normalize()
 if(d>l+m||d<Math.abs(l-m))throw Error('Unreachable '+[x,y,z,d,l+m])
 const pole=vec(side,side<0?-.22-fold*2.35:-.57-fold*1.75,-.43-fold*.45);pole.addScaledVector(axis,-axis.dot(pole)).normalize()
 const h=(l*l-m*m+d*d)/(2*d),E=A.clone().addScaledVector(axis,h).addScaledVector(pole,Math.sqrt(l*l-h*h))
 upper.quaternion.setFromUnitVectors(u,E.clone().sub(A).normalize())
 lower.position.copy(E);lower.quaternion.setFromUnitVectors(v,W.clone().sub(E).normalize());joint.position.copy(W)
 }}
}
const spacing=.125
const L=arm(-1,1),Rgt=arm(1,7)
for(let o of agents){
 let [n,index]=o.name.slice(6).split('.'),j=+index||0
 if(o===ball)S.attach(o)
 else if(/^Crown|Antenna|Trim|Seal|Optical|Eye|Audio/.test(n)||n==='Bearing'&&!j)head.attach(o)
 else if(/Drive|Tread/.test(n))wheel[+(o.position.x>0)].attach(o)
 else if(n==='Piston'||n==='Sleeve'){let id=n==='Sleeve'?Math.floor(j/5):j;[L.upper,L.lower,Rgt.upper,Rgt.lower][id].attach(o)}
 else if(n==='Pivot')(j<4?L.lower:Rgt.lower).attach(o)
 else if(n==='Bearing'&&[2,3,8,9].includes(j))({2:L.lower,3:L.joint,8:Rgt.lower,9:Rgt.joint})[j].attach(o)
 else if(n==='Bearing'&&[4,5].includes(j))jaw[j-4].attach(o)
 else if(n==='Adaptive jaw'||n==='Tactile')jaw[n==='Tactile'?+(j>=4):j].attach(o)
 else if(fingers.includes(o))tool.attach(o)
 else if(/Wrist|Socket|Finger/.test(n)||n==='Bearing'&&[10,11].includes(j))palm.attach(o)
}
// Offset both shoulder sockets together with their bearings. Links retain their bind lengths.
for(let [arm,side,j] of [[L,-1,1],[Rgt,1,7]]){
 arm.A.x+=side*spacing;arm.upper.position.copy(arm.A)
 get('Bearing.00'+j).position.x+=side*spacing
 const axle=new T.Mesh(new T.CylinderGeometry(.203,.203,spacing+.012,40),get('Shoulder').material.clone())
 axle.material.vertexColors=false;axle.rotation.z=H;axle.position.copy(arm.A);axle.position.x-=side*spacing*.62;axle.castShadow=true;bot.add(axle)
}
S.attach(tool);tool.quaternion.identity();ball.position.copy(work)
const offset=vec(0,-.802*1.061,.041*1.061)
for(let [x,w,d,opacity] of [[0,3.8,2.3,.46],[-.78,1,1.18,.73],[.78,1,1.18,.73]]){
 floor(new T.MeshBasicMaterial(halo('#211a42',opacity)),0,0,w,d,.012);let o=S.children.at(-1);bot.add(o);o.position.x=x
}
const swap=group(S),dockA=vec(3.65,2.28,3.55),dockB=vec(4.82,2.28,3.59)
swap.position.set(3.9,1.5,3.93)
const moving=[]
for(let o of [...S.children]){
 if(!o.isMesh||o===ball)continue
 let center=new T.Box3().setFromObject(o).getCenter(vec()),{x,y,z}=center
 if((/^(Scale|Bezel|Readout)/.test(o.name)||o.material.map===window.scaleMap)&&Math.abs(x+2.587)<.01)o.position.z-=.21
 if(x>4.64&&z>-2.32&&z<1.1&&y>0){
 o.position.z-=.65
 if(/^(Head|Nozzle|Cooling)/.test(o.name)||Math.abs(y-1.678)<.001&&x>7)moving.push([o,o.position.x])
 }
 if(x>3.1&&x<5.34&&y>1.1&&z>3){
 if(o.name.startsWith('Flat jaw')||x<4.25&&y>1.5)swap.attach(o)
 else if(!excluded.includes(o))S.remove(o)
 }
}
swap.position.copy(dockB);swap.rotation.x=pi
const steel=0x8190af,navy=0x34405f
function block(parent,c,x,y,z,w,h,d){let o=part(c,x,y,z,w,h,d);parent.add(o);return o}
block(swap,navy,0,.065,0,.55,.15,.22)
// Index dots make each drive wheel's rotation readable in side view.
wheel.forEach((hub,i)=>{
 const dot=new T.Mesh(new T.SphereGeometry(.029,16,10),new T.MeshStandardMaterial({color:0xabc1dd,metalness:.46,roughness:.32}))
 dot.position.set((i?1:-1)*.244,.29,0);hub.add(dot)
})
const slides=swap.children.filter(o=>o.name.startsWith('Flat jaw')).map(o=>[o,o.position.x])
for(let f of [-1,1])block(swap,steel,f*.24,.178,-.14,.125,.08,.136)
function collar(parent,y,r,h,color){
 const o=new T.Mesh(new T.CylinderGeometry(r,r,h,40),new T.MeshStandardMaterial({color,metalness:.52,roughness:.31}))
 o.castShadow=o.receiveShadow=true;o.position.y=y;parent.add(o);return o
}
const flange=group(bot),ring=collar(flange,.166,.169,.04,steel)
collar(flange,.192,.153,.014,navy)
collar(swap,.013,.148,.16,navy)
collar(swap,-.106,.133,.08,steel)
const marks=[-1,1].map(f=>block(ring,0x8fffe9,.166*f,0,0,.015,.027,.063))

// A thin luminous band on the actual rotating wrist, plus a readable
// status for small screens. Both are sampled from the same joint pose.
const latchBand=new T.Mesh(new T.CylinderGeometry(.177,.177,.047,48,1,true),new T.MeshBasicMaterial({color:0x58f3ca}))
ring.add(latchBand)
latchBand.visible=false
const latchBadge=document.createElement('div')
latchBadge.id='wristState'
latchBadge.hidden=true
latchBadge.setAttribute('role','status')
latchBadge.style.cssText='position:absolute;left:clamp(10px,2vw,24px);top:calc(var(--top) + 14px);z-index:2;pointer-events:none;background:#102940ed;color:white;padding:9px 13px 10px 40px;border-radius:11px;overflow:hidden;box-shadow:0 2px 8px #192f481c;font:600 13px/1.25 var(--prose-font);min-width:70px'
latchBadge.innerHTML='<svg aria-hidden="true" width="21" height="24" viewBox="0 0 24 24" fill="none" stroke="var(--signal)" stroke-width="2" stroke-linecap="round" style="position:absolute;left:10px;top:12px"><path/><rect x="4" y="10" width="16" height="11" rx="3"/><path d="M12 15v2"/></svg><span style="display:block;color:#bfcee1;font:600 10px/1.4 var(--prose-font);letter-spacing:1.4px">WRIST</span><strong></strong><i style="position:absolute;bottom:0;left:0;width:100%;height:3px;transform-origin:left;background:var(--signal)"></i>'
// Keep the live region for screen readers without a competing corner badge.
latchBadge.style.clipPath='inset(50%)'
document.body.appendChild(latchBadge)
const shackle=latchBadge.querySelector('path'),statusText=latchBadge.querySelector('strong'),meter=latchBadge.querySelector('i')
function showLatch(x,value){
 const v3=x>=redesign
 const release=v3?unbolt:releaseAt,free=v3?parked:drop
 const engage=v3?secure:lockAt,done=v3?test3(take):take
 const begin=v3?parkV2:rackAt,finish=done+3.3
 const active=x>=begin&&x<finish
 latchBadge.hidden=!active
 latchBand.visible=active
 if(!active)return
 const state=x<release?'Locked':x<free?'Unlocking':x<engage?'Unlocked':x<done?'Locking':'Locked'
 const color=state==='Locked'?'#54f4c3':state.startsWith('Unlock')?'#ffb253':'#87dbff'
 if(statusText.textContent!==state){
  statusText.textContent=state
  latchBadge.style.setProperty('--signal',color)
  latchBand.material.color.set(color)
 }
 // One brief confirmation at the actual latch, then return to the idle color.
 const confirm=smooth(x,done-.12,done+.05)*(1-smooth(x,done+.15,done+.6))
 latchBand.material.color.set(color).lerp(new T.Color(0xccfff4),confirm*.65)
 const fadeIn=smooth(x,begin,begin+.4),fadeOut=1-smooth(x,finish-.55,finish)
 // Subdue only the long V3 tray exchange. Use source time for replay and seeking.
 const quiet=v3?smooth(x,free+3,free+5)*(1-smooth(x,engage-3,engage-1)):0
 latchBadge.style.opacity=String(fadeIn*fadeOut)
 latchBadge.style.backgroundColor='rgba(16,41,64,'+(.93-.21*quiet)+')'
 latchBadge.style.transformOrigin='top left'
 latchBadge.style.transform='scale('+(1-.10*quiet)+')'
 latchBadge.style.boxShadow=quiet>.99?'none':'0 2px 8px #192f481c'
 meter.style.transform='scaleX('+value+')'
 shackle.setAttribute('d','M7 10V7a5 5 0 0 1 10 0v'+(3*value)+' M17 7h'+(3*(1-value)))
 for(const mark of marks)mark.material.emissive.set(color)
}

for(let p of [dockA,dockB]){
 part(steel,p.x,1.124,p.z,.92,.038,.52)
 for(let f of [-1,1]){
 if(p===dockA)part(steel,p.x+f*.26,2.024,p.z+.143,.115,.06,.043)
 part(navy,p.x+f*.26,1.593,p.z+.29,.11,.90,.115)
 part(steel,p.x+f*.26,(p===dockA?2.024:2.032),p.z+.231,.14,.06,.162)
 }
}
const feed=S.getObjectByName('Feed'),positions=feed.geometry.attributes.position,original=positions.array.slice()
feed.updateMatrixWorld();const weights=Array.from({length:positions.count},(_,i)=>T.MathUtils.smoothstep(3.46-vec().fromBufferAttribute(positions,i).applyMatrix4(feed.matrixWorld).y,0,.83))
const dir=vec(1,0,0).applyQuaternion(feed.quaternion.clone().invert()).divide(feed.scale)
const key=S.getObjectByName('Key.061'),keyY=key.position.y,top=new T.Box3().setFromObject(key).max.y
const lamp=part(navy,4.68,1.72,-1.34,.39,.18,.72),button=part(0x88c7ec,4.57,1.84,-1.34,.23,.068,.49)
part(steel,4.845,1.62,-1.34,.075,.12,.5)
const cad=part(0x5990ca,-2.02,1.873,-4.37,1.1,.038,.04)
const timing=[],rest=[-1.035,2.37,.79],idle=[1.14,1.59,.81]
let state={x:.94,z:2.25,yaw:0,drive:0,look:[-.36,.18,.13],left:rest,right:idle,open:.04,lock:1,gap:0,press:0,print:0,travel:0},end=0
function step(dt,name,changes={}){
 let next={...state,...changes};timing.push({start:end,dt,name,from:state,to:next});state=next;end+=dt
}
function turn(yaw,name){step(Math.abs(yaw-state.yaw)>2?2.75:1.68,name,{yaw,look:[0,.09,0]})}
function roll(distance,dt,name){step(dt,name,{drive:state.drive+distance,x:state.x+distance*Math.sin(state.yaw),z:state.z+distance*Math.cos(state.yaw)})}
const bench='Approach bench',design='CAD workstation',print='Printer control',dock='Align with dock',home='Return home'
step(1.3,'Listen',{look:[.22,-.09,-.07]})
step(1.55,'Seat',{look:[-.2,.48,.02]})
step(1.15,'Locate',{look:[-.78,.26,.06]})
roll(-.62,1,bench);turn(-H,bench);roll(2.46,2.25,bench);turn(0,bench);roll(.69,1.24,bench)
step(.98,'Inspect',{left:[-1.65,2.18,.48],look:gazeStart()})
function gazeStart(){return [-1.12,.32,.04]}
const scan=end
const gaze=[[-1.12,.32,.04],[-.97,.42,.05],[-.61,.5,-.03],[.21,.55,-.06]]
for(let look of gaze)step(1,'Scan',{look})
step(1.22,'Return gaze',{look:gaze[0]})
const match=end
for(let look of gaze)step(1.46,'Match',{look})
step(1.14,'Candidates',{look:[-.77,.42,0]})
const weigh=end
step(1.52,'Left scale',{look:[-.88,.55,.07]});step(1.52,'Right scale',{look:[-.46,.6,-.06]})
step(1.42,'Select',{look:[-.6,.44,0]})
const predict=end
step(1.1,'Forecast',{look:[-.54,.29,.04]});step(1.9,'Follow',{look:[.82,.32,-.02]})
step(1.04,'Seat',{look:[.82,.56,.02]});step(2.1,'Check')
// Parallel slides, each referenced to the inner face of its rigid contact pad.
for(const [o] of slides)o.visible=false
const carriers=[],pads=[]
function solid(parent,color,x,y,z,w,h,d,r){
 const shape=new T.Shape(),u=w/2-r,v=h/2-r
 shape.moveTo(-u,-v);shape.lineTo(u,-v);shape.lineTo(u,v);shape.lineTo(-u,v);shape.closePath()
 const geom=new T.ExtrudeGeometry(shape,{depth:d-2*r,bevelThickness:r,bevelSize:r,bevelSegments:4})
 geom.translate(0,0,-d/2+r)
 const o=new T.Mesh(geom,new T.MeshStandardMaterial({color,roughness:.34,metalness:.26}))
 o.position.set(x,y,z);o.castShadow=o.receiveShadow=true;parent.add(o);return o
}
solid(swap,navy,0,.12,0,.71,.14,.236,.024)
for(let f of [-1,1]){
 let slider=group(swap);carriers.push(slider)
 solid(slider,steel,-f*.094,.157,0,.35,.078,.155,.012)
 solid(slider,0xdde4f6,f*.087,.45,0,.11,.656,.219,.023)
 solid(slider,navy,f*.089,.216,0,.135,.127,.239,.018)
 const pad=solid(slider,0x475572,f*.016,.591,0,.032,.332,.18,.006)
 pad.name='V1 pad';pads.push(pad)
 solid(slider,0x87e3ed,f*.089,.213,-.123,.066,.023,.012,.004)
}
const eyes=['Eye','Eye.001'].map(n=>{let o=get(n);return [o,o.scale.y]})
floor(new T.MeshBasicMaterial(halo('#473864',.38)),work.x,work.z,.68,.68,1.094)
const contactShade=S.children.at(-1)
const attempt=end,reachX=work.x-state.x,reachZ=work.z-state.z,gripY=work.y+.60,height=.42
const approach=[reachX,gripY+height,reachZ],pinch=[reachX,gripY,reachZ]
step(1.35,'Refocus',{look:[-.63,.48,-.035]})
step(1.12,'Align',{left:[reachX,2.59,.86],gap:-.17})
step(.89,'Extend',{left:approach})
step(1.04,'Lower',{left:pinch,look:[-.63,.545,.025]})
const closing=end
step(.76,'Close',{gap:-.06})
const contact=end
step(.32,'Contact')
const lift=end
// The arm follows a single minimum-jerk lift in physical time. The replay slows at incipient slip.
const g=9.81*.7/.04,slow=6,duration=.98,cut=.79
const riseAt=u=>height*T.MathUtils.smootherstep(u,0,duration)
const detachHeight=riseAt(cut),r=cut/duration,upSpeed=height*30*r*r*(1-r)*(1-r)/duration
const slip=lift+cut
// After static support is lost, kinetic friction carries 84% of the weight until the equator clears the pad.
const skidA=.16*g,edge=.591+.332/2-.006-.60
const sliding=u=>detachHeight+upSpeed*u-skidA*u*u/2
function edgeTime(){
 let lo=0,hi=.23
 for(let i=0;i<48;i++){let u=(lo+hi)/2;if(riseAt(cut+u)-sliding(u)<edge)lo=u;else hi=u}
 return hi
}
const skidTime=edgeTime(),exitSpeed=skidA*skidTime-upSpeed,atExit=sliding(skidTime)
const hitSpeed=Math.sqrt(exitSpeed**2+2*g*atExit),airTime=(hitSpeed-exitSpeed)/g
const impact=slip+slow*(skidTime+airTime),free=slip+slow*skidTime
const rebound=.42,settled=impact+slow*2*hitSpeed*(rebound+rebound**2+rebound**3+rebound**4)/g
step(cut,'Lift',{left:[reachX,gripY+detachHeight,reachZ],look:[-.63,.41,.022]})
step(free-slip,'Skid')
step(impact-free,'Fall',{left:approach})
step(settled-impact,'Follow',{look:[-.638,.55,-.045]})
step(.19,'Check landing',{look:[-.638,.585,-.038],right:[1.16,1.62,.8]})
step(.3,'Pause',{look:[-.62,.545,-.04],right:idle})
const withdraw=end
step(.42,'Release',{gap:-.16,look:[-.63,.51,-.045]})
step(.92,'Inspect pads',{left:[-1.34,2.46,1.02],look:[-.89,.292,.095]})
step(.62,'Check',{look:[-.84,.31,.12]})
step(1.04,'Look back',{left:[-1.65,2.18,.48],gap:0,look:[-.61,.525,-.095]})
const reflect=end
step(.64,'Observe',{look:[-.63,.54,-.055]})
const learn=end
step(2.82,'Learn',{look:[-.64,.51,-.025]})
// Recheck the measured center. The first grasp is not retroactively offset.
const recall=end
step(1.3,'Recall lift',{look:[-.635,.404,.02]})
step(1.34,'Recall slip',{look:[-.637,.54,-.045]})
const measure=end
step(1.04,'Measure left',{look:[-.78,.54,-.025]})
step(1.1,'Measure right',{look:[-.47,.535,.04]})
step(.64,'Locate center',{look:[-.63,.52,.02]})
const align=end
step(1.18,'Open above part',{left:[reachX-.15,2.59,.86],gap:-.17})
step(.88,'Approach',{left:[reachX-.115,approach[1],reachZ],look:[-.66,.422,.03]})
const correct=end
step(.82,'Center jaws',{left:approach,look:[-.63,.43,0]})
const centered=end
step(.54,'Confirm center')
step(1.04,'Lower vertically',{left:pinch,look:[-.63,.545,.025]})
const retry=end,delay=retry-closing
// Use exactly the same jaw closure, lift, slip and landing as the control trial.
for(let seg of timing.filter(s=>s.start>=closing-1e-6&&s.start<reflect-1e-6))step(seg.dt,seg.name,seg.to)
const compare=end
step(1.92,'Compare trials',{look:[-.62,.5,.055]})
const consider=end
step(1.02,'Inspect pads',{left:[-1.39,2.39,.91],look:[-.93,.31,-.066],gap:-.08})
step(.59,'Dry squeeze',{gap:.044})
step(.68,'Release pads',{gap:0})
step(1.24,'Consider force',{left:[-1.65,2.18,.48],look:[-.64,.51,-.035]})
step(1.55,'Next hypothesis')
// Trial 02. Repeat the same centered approach and change the commanded normal force only.
const forceStart=end
step(1.21,'Prepare',{left:[reachX,2.59,.86],gap:-.17,look:[-.63,.425,.03]})
step(.94,'Align pads',{left:approach})
step(1.06,'Lower',{left:pinch,look:[-.63,.545,.025]})
step(.78,'Close',{gap:-.06})
const touch=end
step(.65,'Preload')
step(.6,'Measure')
const ramp=end
step(1.38,'Increase force')
const raise=end
step(.83,'Low lift',{left:[reachX,gripY+.21,reachZ],look:[-.63,.47,.012]})
const check=end
step(.68,'Check pressure',{look:[-.633,.474,-.02]})
const lower=end
step(.95,'Set down',{left:pinch,look:[-.62,.549,-.035]})
const supported=end
step(.34,'Confirm support')
const unload=end
step(1.06,'Reduce load')
const open=end
step(.54,'Open pads',{gap:-.17})
step(1.04,'Clear sphere',{left:approach,look:[-.63,.46,-.03]})
step(.86,'Retract',{left:[-1.29,2.49,1.01],look:[-.87,.29,.075]})
const inspect=end
step(1.05,'Check pads',{look:[-.81,.3,.111]})
step(1.29,'Observe sphere',{left:[-1.65,2.18,.48],gap:0,look:[-.62,.52,-.061]})
const conclusion=end
step(2.4,'Reflect',{look:[-.61,.52,-.015]})
// One episode, followed by a simulated retrieval check. No new grasp is executed.
const review=end
step(1.36,'Review the sample',{look:[-.65,.54,.05]})
step(1.87,'Compare alignment',{look:[-.61,.47,-.045]})
const compareForce=end
step(1.6,'Recall contact',{left:[-1.36,2.41,.91],look:[-.86,.3,.085],gap:-.05})
step(1.86,'Check pressure',{look:[-.88,.28,-.05]})
const update=end
step(1.65,'Review constraints',{left:[-1.65,2.18,.48],look:[-.63,.52,-.035],gap:0})
step(1.61,'Store evidence',{look:[-.57,.46,.05]})
const retrieve=end
step(1.4,'Recall check',{look:[-.64,.51,.016]})
step(2.24,'Next decision',{look:[-.62,.49,.002]})

function loadAt(t){
 const f=.25*(smooth(t,touch,touch+.65)+smooth(t,ramp,raise))*(1-smooth(t,unload,open))
 return {f,pressure:f*1000/10,capacity:2*.30*f,weight:24*.00981}
}

const trialTime=t=>t>=retry?t-delay:t

function ballHeight(time,hand){
 if(time<lift)return 0
 if(time<slip)return hand[1]-gripY
 let u=(time-slip)/slow
 if(u<skidTime)return sliding(u)
 u-=skidTime
 if(u<airTime)return Math.max(0,atExit-exitSpeed*u-.5*g*u*u)
 u-=airTime
 for(let i=1;i<=4;i++){
  const vy=hitSpeed*rebound**i,duration=2*vy/g
  if(u<duration)return Math.max(0,vy*u-.5*g*u*u)
  u-=duration
 }
 return 0
}
const $=id=>document.getElementById(id),seek=$('seek'),play=$('play'),speed=$('speed')
let t=0,last=0,rate=1,paused=location.hash==='#inline',observer=false,manual=false


const study=end
step(1.65,'Inspect V1',{left:[-1.36,2.41,.91],look:[-.86,.3,.085],gap:-.05})
step(1.77,'Locate the contacts',{look:[-.61,.51,-.02]})
const spread=end
step(1.85,'Examine the sphere',{look:[-.56,.49,-.04]})
step(2.06,'Compare the contact areas',{look:[-.68,.51,.03]})
const proposal=end
step(1.85,'Check the profile',{look:[-.61,.49,.01]})
step(2.15,'Plan a test',{left:[-1.65,2.18,.48],look:[-.63,.49,-.02],gap:0})

const evolve=end
step(1.35,'Check wrist',{left:[-1.36,2.41,.91],look:[-.86,.3,.085],gap:-.06})
step(.68,'Check travel',{gap:.01})
step(1.37,'Stow V1',{left:rest,look:[-.68,.06,0],gap:0})
const depart=end
roll(-1.4,1.77,design)
turn(-pi,design)
roll(2.54,2.4,design)
const arrive=end
step(.82,'Locate key',{look:[.46,.41,0]})
const keyPoint=[-1.52+2.83,top+.228*1.061,-1.62+3.322-.349*1.061]
step(1.2,'Reach keyboard',{right:[keyPoint[0],1.94,keyPoint[2]],look:[.49,.4,0]})
step(.57,'Touch key',{right:keyPoint})
step(.29,'Load study',{press:1})
const run=end
step(.32,'Release',{press:0})
step(.54,'Clear key',{right:[keyPoint[0],1.96,keyPoint[2]]})
step(1.14,'Read model',{right:idle,look:[.14,.03,-.045]})
roll(-1.38,1.95,design)
step(1.65,'Review flat contact',{look:[.21,.015,-.01]})
const profileAt=end
step(1.65,'Measure sphere',{look:[.30,.03,0]})
step(1.52,'Extract radius',{look:[.13,.08,-.02]})
const curveAt=end
step(1.95,'Construct pad',{look:[.24,.02,.03]})
step(1.68,'Mirror pair',{look:[.07,.055,-.03]})
const assembled=end
step(1.8,'Inspect assembly',{look:[.17,.035,.02]})
step(2.3,'Save draft',{look:[.19,.075,-.03]})
const simulate=end
step(2.75,'Project V2',{look:[.34,.11,.015]})
const clampAt=end
step(2.35,'Close V2',{look:[.35,.155,-.025]})
const preloadAt=end
step(2.85,'Set force',{look:[.31,.16,.018]})
const balanceAt=end
step(3.65,'Compare loads',{look:[.32,.19,-.025]})
const testLift=end
step(2.65,'Lift virtually',{look:[.32,-.028,0]})
const heldAt=end
step(1.55,'Check for slip',{look:[.34,-.015,.035]})
step(2.55,'Record dry result',{look:[.31,.02,-.015]})
const fab=end
step(2.34,'Send CAD',{look:[.19,.06,-.02]})
const toPrinter=end
roll(.40,.94,print)
turn(-1.5*pi,print)
roll(4.48,4.13,print)
const controlsAt=end
const push=[.7,1.874+.228*1.061,4.57-2.96-.349*1.061]
step(.74,'Raise hand',{right:[1,2.24,.77],look:[.42,.32,0]})
step(.87,'Reach control',{right:[.7,2.34,push[2]],look:[.36,.32,.03]})
step(.59,'Touch control',{right:push})
step(.29,'Start printer',{print:1})
const start=end
step(.32,'Release control',{print:0})
step(.49,'Clear control',{right:[.7,2.34,push[2]]})
step(.89,'Withdraw hand',{right:[1,2.24,.77]})
step(1.05,'Watch bed',{right:idle,look:[.22,.27,-.035]})
const buildAt=end
for(let i=0;i<4;i++)step(3.2,'Deposit layers',{look:[i%2?.32:.11,.30+.025*i,i%2?-.024:.018]})
const built=end
step(1.75,'Park nozzle',{look:[.26,.39,.01]})
step(1.24,'Raise pallet',{look:[.19,.32,-.03]})
const ship=end
step(3.92,'Transfer to rack',{look:[.87,.34,.04]})
const across=end
step(1.84,'Slide to nest',{look:[1.02,.25,0]})
const fitAt=end
step(1.16,'Seat both fingers')
step(.55,'Latch inserts')
const latched=end
step(1.13,'Clear lift',{look:[.74,.21,0]})
step(1.05,'Clear aisle',{look:[.39,.17,.02]})
const leave=end
roll(-.68,.93,dock);turn(-2*pi,dock);roll(2.42,2.22,dock);turn(-1.5*pi,dock);roll(2.98,2.6,dock);turn(-2*pi,dock);roll(.51,1,dock)
const rackAt=end
const pose=(p,h=0,z=0)=>[p.x-5.26,p.y+h,p.z-2.29+z]
const old=dockA,next=dockB
step(1.25,'Align V1',{left:pose(old,.22,-.26),look:[-.6,.34,0]})
step(.55,'Center V1',{left:pose(old,.22)})
step(.78,'Seat V1',{left:pose(old)})
const releaseAt=end
step(.88,'Unlock wrist',{lock:0})
const drop=end
step(.75,'Lift wrist',{left:pose(old,.3)})
step(.54,'Clear socket',{left:pose(old,.3,-.22)})
step(1.32,'Change tool',{left:pose(next,.3,-.22),look:[-.34,.36,.06]})
step(.54,'Align socket',{left:pose(next,.3)})
step(.79,'Dock wrist',{left:pose(next)})
const lockAt=end
step(.88,'Lock wrist',{lock:1})
const take=end
step(.82,'Lift tool',{left:pose(next,.22)})
step(.63,'Clear cradle',{left:pose(next,.22,-.26)})
step(1.25,'Check tool',{left:[-1.025,2.89,1.065],look:[-.74,.37,-.05]})
const cycle=end
step(.92,'Close V2',{gap:.102})
step(.84,'Open V2',{gap:0})
step(1.85,'V2 ready',{look:[-.68,.29,.04]})
const returnAt=end
step(1.55,'Stow curved jaws',{left:rest,look:[-.26,.14,.02]})
roll(-.55,1.12,bench)
turn(-2.5*pi,bench)
const crossRoom=end
roll(6.78,5.98,bench)
turn(-2*pi,bench)
roll(.62,1.02,bench)
const station=end
step(1.45,'Confirm sphere',{left:[-1.65,2.18,.48],look:[-.63,.5,-.025]})
const probeAt=end
const vGrip=work.y+.592,vReach=[reachX,2.615,reachZ-.04],vPinch=[reachX,vGrip,reachZ-.04]
step(1.22,'Open V2',{left:[reachX,2.64,.89],gap:-.05,look:[-.63,.39,.012]})
step(1.06,'Center V2',{left:vReach})
step(1.32,'Lower V2',{left:vPinch,look:[-.63,.545,.025]})
const squeezeAt=end
step(1.02,'Clamp',{gap:.0658})
const contactAt=end
step(1.08,'Preload')
const realLift=end
const stroke=.595*.35/.48,trialDuration=1.26,catchTime=.789
const liftCurve=u=>stroke*T.MathUtils.smootherstep(u,0,trialDuration)
const loseAt=realLift+catchTime
const slowRate=10
const r0=catchTime/trialDuration,vy0=stroke*30*r0*r0*(1-r0)*(1-r0)/trialDuration
const dropY=liftCurve(catchTime)
const gravityReal=9.81*.35/.020
const slideG=gravityReal*(1-2*.30*.25/(.024*9.81))
const parting=.047
const leaveY=dropY+vy0*parting-.5*slideG*parting**2,leaveV=vy0-slideG*parting
const flight=(leaveV+Math.sqrt(leaveV**2+2*gravityReal*leaveY))/gravityReal
const touchDown=loseAt+(parting+flight)*slowRate
const returnSpeed=gravityReal*flight-leaveV,cor=.34
const stableAt=touchDown+slowRate*2*returnSpeed*(cor+cor**2+cor**3+cor**4)/gravityReal
// Same time base for the wrist, the slipping part and the height plot.
const slowed=(stableAt-loseAt)/slowRate
const rampBack=2*(trialDuration-catchTime-slowed)/(1+1/slowRate)
function wristCurve(t){
 if(t<=loseAt)return liftCurve(t-realLift)
 if(t<=stableAt)return liftCurve(catchTime+(t-loseAt)/slowRate)
 const x=Math.min(1,(t-stableAt)/rampBack)
 return liftCurve(catchTime+slowed+rampBack*(x/slowRate+(1-1/slowRate)*(x**3-.5*x**4)))
}
step(catchTime,'Lift',{left:[reachX,vGrip+dropY,reachZ-.04],look:[-.63,.44,.018]})
step(touchDown-loseAt,'Slip')
step(stableAt-touchDown,'Settle')
step(rampBack,'Finish stroke',{left:[reachX,vGrip+stroke,reachZ-.04]})
const inspectReal=end
step(1.12,'Inspect contact',{look:[-.63,.51,-.04]})
const setBack=end
step(1.28,'Set down',{left:vPinch,look:[-.63,.54,-.015]})
const releaseReal=end
step(.92,'Open V2',{gap:-.05})
step(1.27,'Withdraw',{left:vReach,look:[-.64,.43,.03]})
step(1.42,'Look at pads',{left:[-1.39,2.39,.91],look:[-.84,.31,.035],gap:0})
const contrastAt=end
step(1.56,'Look at sample',{left:[-1.65,2.18,.48],look:[-.63,.52,-.04]})
step(2.95,'Compare paths',{look:[-.63,.43,.03]})
const hypothesis=end
step(1.63,'Check lining',{left:[-1.34,2.44,.95],look:[-.87,.31,.056]})
step(1.74,'Consider surface',{left:[-1.65,2.18,.48],look:[-.61,.49,-.025]})
const sweepAt=end,caseTime=3.45
for(let i=0;i<3;i++){
 step(1.58,'Run friction case',{look:[-.63,.416,.013]})
 step(caseTime-1.58,'Read result',{look:[-.63,i?.535:.418,-.03]})
}
const inference=end
step(3.85,'Retain hypothesis',{look:[-.64,.5,.018]})
const redesign=end,originalSteps=timing.slice(),wheelOffset=state.drive-originalSteps.find(s=>s.start===evolve).from.drive
function repeatPath(lo,hi,extra={}){
 for(const s of originalSteps)if(s.start>=lo&&s.start<hi)
 step(s.dt,s.name,{...s.to,drive:s.to.drive+wheelOffset,yaw:s.to.yaw-2*pi,...extra})
}
repeatPath(evolve,ship)
const queue=end
repeatPath(leave,rackAt)
const parkV2=end
step(1.45,'Approach B',{left:pose(next,.25,-.26),look:[-.34,.36,.06]})
step(.65,'Align B',{left:pose(next,.25)})
step(.91,'Seat drive',{left:pose(next)})
const unbolt=end
step(.88,'Release drive',{lock:0})
const parked=end
step(.81,'Clear',{left:pose(next,.3)})
step(.62,'Back',{left:pose(next,.3,-.25)})
step(1.3,'Watch',{left:rest,look:[-.34,.48,.01]})
roll(-.68,1.1,dock);turn(-4.5*pi,dock);roll(2.32,2.1,dock);turn(-4*pi,dock);const unloadV2=end
step(1.16,'Support',{right:[1.23,2.27,.52]})
step(.55,'Unclip')
const offV2=end
step(1.16,'Lower')
step(2.08,'Return inserts',{look:[.37,.45,.03]})
step(1.35,'Store inserts')
const sendV3=end
for(const s of originalSteps)if(s.start>=ship&&s.start<leave)step(s.dt,s.name,{look:[.36-.73*T.MathUtils.smoothstep(s.start,ship,fitAt),.43,0]})
const pickV3=end;turn(-4.5*pi,dock)
step(.64,'Check return path',{look:[-1.08,.19,-.03],right:idle})
roll(-2.32,2.46,dock);turn(-4*pi,dock);roll(.68,1.1,dock)
step(1.38,'Approach socket',{right:idle,left:pose(next,.30,-.22),look:[-.34,.36,.06]})
step(.54,'Align',{left:pose(next,.30)})
step(.79,'Lower',{left:pose(next)})
const secure=end
repeatPath(lockAt,realLift)
const trial=end
step(2.65,'Lift V3',{left:[reachX,vGrip+stroke,reachZ-.04],look:[-.63,.425,.008]})
step(3.25,'Watch hold',{look:[-.6,.425,-.035]})
const lower3=end,carry=end
const hub=.533,depth=4.159,flatY=1.283,highY=2.045
step(1.95,'Clear samples',{left:[reachX,highY+.592,1.23],look:[-.38,.36,.01]})
roll(-.74,1.8,'Back clear')
const swing=end
step(3.65,'Face destination',{yaw:state.yaw+H,left:[-1.18,highY+.592,.98],look:[-.95,.34,.016]})
const transport=end
roll(1.92,3.35,'Carry')
const steer=end
step(2.68,'Turn in',{yaw:state.yaw-pi/3,left:[-1.13,highY+.592,1.21],look:[-.72,.36,0]})
roll(.76,1.9,'Approach')
const approachSeat=end
const fitX=(hub-state.x)*Math.cos(state.yaw)-(depth-state.z)*Math.sin(state.yaw),fitZ=(hub-state.x)*Math.sin(state.yaw)+(depth-state.z)*Math.cos(state.yaw)
step(2.15,'Register',{left:[fitX,1.905+.592,fitZ],look:[-.62,.36,-.018]})
const descend=end
step(2.1,'Lower',{left:[fitX,flatY+.592+.18,fitZ],look:[-0.62,.55,.012]})
step(1.34,'Approach lip',{left:[fitX,flatY+.592,fitZ],look:[-0.62,.615,0]})
const easeOut=end
step(1.85,'Guide into cup',{gap:-.006})
const down3=end
step(1.18,'Open fingers',{gap:-.068})
const clearSeat=end
step(1.75,'Clear rim',{left:[fitX,2.502,fitZ],look:[-.62,.52,-.03]})
step(1.95,'Inspect fit',{left:[-1.30,2.49,.74],gap:0,look:[-.62,.575,.01]})
const verifySeat=end
step(1.15,'Confirm',{look:[-.62,.56,-.025]})
step(1.15,'Record fit',{look:[-.62,.46,-.035]})
const logAt=end
step(3.25,'Recall V1',{look:[-.85,.4,.035]})
step(3.25,'Recall V2',{look:[-.91,.38,-.012]})
step(3.45,'Retain V3',{look:[-.62,.51,.025]})
const saved=end
step(4.5,'Save trial',{look:[-.62,.43,.005]})
const at3=x=>redesign+x-evolve,test3=x=>secure+x-lockAt
const sceneTime=x=>x<redesign?x:x<queue?evolve+(x-redesign):x<parkV2?leave+(x-queue):x<sendV3?rackAt:x<pickV3?ship+(x-sendV3):x<secure?lockAt:Math.min(realLift,lockAt+(x-secure))
let third=false,now3=0
const height3=x=>stroke*(smooth(x,trial,trial+2.65)-smooth(x,lower3,down3))
seek.max=end



// Preview only. Back off the printer, then round the approach to the rack.
// Heading follows the curve tangent. Integrate distance for wheel rotation.
const rackStart=timing.find(k=>k.start===leave).from
const rackEnd=timing.find(k=>k.start===rackAt).from
const dockPath=new T.QuadraticBezierCurve3(
 vec(rackStart.x-.68,0,rackStart.z),
 vec(rackEnd.x,0,rackStart.z+1.76),
 vec(rackEnd.x,0,rackEnd.z))
const rackLength=dockPath.getLength()
// The second print runs while the robot travels directly from CAD to the rack.
// The exchange jig handles the insert transfer with the drive on its supports.
const depart3=at3(assembled)+.7, dock3=secure-2.71
const from3=timing.find(s=>s.start===at3(assembled))?.from||timing.find(s=>s.start<=depart3&&s.start+s.dt>depart3).from
const route3=new T.CubicBezierCurve3(vec(from3.x,0,from3.z),vec(from3.x+2.3,0,from3.z),vec(rackEnd.x,0,.14),vec(rackEnd.x,0,rackEnd.z))
const length3=route3.getLength()
function travel3(t,drive){
 const delta=from3.drive+length3-timing.find(s=>s.start===secure).from.drive
 if(t>=secure)return drive+delta
 if(t>=parkV2){
  bot.position.set(rackEnd.x,0,rackEnd.z);bot.rotation.y=-4*pi
  return from3.drive+length3
 }
 const elapsed=window.previewClock()-45.65
 const q=T.MathUtils.smoothstep(elapsed,.51,2.2)
 const dir=route3.getTangentAt(q)
 bot.position.copy(route3.getPointAt(q))
 bot.rotation.y=-3*pi-(pi-Math.atan2(dir.x,dir.z))*T.MathUtils.smoothstep(elapsed,0,.73)
 return from3.drive+length3*q
}

function previewDrive(t,drive){
 if(window.previewActive?.()&&t>=depart3)return travel3(t,drive)+rackStart.drive-.68+rackLength-rackEnd.drive
 if(!window.previewActive?.()||t<leave)return drive
 const offset=rackStart.drive-.68+rackLength-rackEnd.drive
 if(t>=rackAt)return drive+offset
 const f=(t-leave)/(rackAt-leave)
 const back=smooth(f,0,.19)
 const q=T.MathUtils.smoothstep(f,.18,1)
 const dir=dockPath.getTangentAt(q)
 const angle=rackEnd.yaw+Math.atan2(dir.x,dir.z)
 bot.rotation.y=rackStart.yaw+(angle-rackStart.yaw)*smooth(f,.02,.33)
 bot.position.copy(dockPath.getPointAt(q))
 bot.position.x+=.68*(1-back)
 return rackStart.drive-.68*back+q*rackLength
}

function poseAt(t){
 let s=timing.find(s=>s.start+s.dt>=t)||timing.at(-1),u=T.MathUtils.smootherstep(t,s.start,s.start+s.dt)
 // Short acceleration ramps and a constant-speed middle section for the drive.
 if(s.to.drive!==s.from.drive||s.to.yaw!==s.from.yaw){
 const q=T.MathUtils.clamp((t-s.start)/s.dt,0,1),h=window.previewActive?.()&&s.to.yaw!==s.from.yaw ? .16 : .28,w=Math.min(q,1-q)
 const v=(w<h?w*w*w/(h*h)*(1-w/(2*h)):w-h/2)/(1-h)
 u=q>.5?1-v:v
 }
 const mix=(x,y)=>x+(y-x)*u,read=n=>Array.isArray(s.from[n])?s.from[n].map((v,i)=>mix(v,s.to[n][i])):mix(s.from[n],s.to[n])
 bot.position.set(read('x'),0,read('z'));bot.rotation.y=read('yaw')
 const travelDrive=previewDrive(t,read('drive'))
 wheel.forEach((o,i)=>o.rotation.x=(travelDrive+(i?-1:1)*(.73*1.061)*bot.rotation.y)/(.52*1.061))
 let [y,p,r]=read('look')
 const dy=s.to.yaw-s.from.yaw,dist=s.to.drive-s.from.drive
 const phase=(t-s.start)/s.dt, pulse=Math.sin(pi*phase)**2
 const short=window.previewActive?.(),shuttle=short&&t>=depart3&&t<secure
 const onBend=short&&t>=leave&&t<rackAt||shuttle
 if(shuttle){
  const u=smooth(t,depart3,parkV2)
  y=.19-.53*u;p=.06+.30*u;r=0
 }
 const lead=onBend?0:Math.sign(dy)*.32*pulse*(1-phase)
 head.rotation.set(p+.026*Math.sign(dist)*pulse*Math.cos(pi*phase),y+lead,onBend?0:r-.045*Math.sign(dy)*pulse,'YXZ')
 const left=read('left'),right=read('right');right[1]-=.026*(read('press')+read('print'))
 if(t>=queue&&t<parkV2+1.45)left[2]+=(.36-.14*T.MathUtils.smootherstep(t,queue+8.1,queue+9.45))*T.MathUtils.smootherstep(t,queue,queue+1.6)*(1-T.MathUtils.smootherstep(t,parkV2-.9,parkV2+1.45))
 if(shuttle){
  right.splice(0,3,...idle)
  if(t<parkV2)left.splice(0,3,...rest)
  if(t>=parked&&t<secure){
   const clock=window.previewClock()-.95
   const lift=smooth(clock,47.75,47.97)*(1-smooth(clock,48.94,49.125))
   const back=smooth(clock,47.94,48.15)*(1-smooth(clock,48.71,48.95))
   left.splice(0,3,...pose(dockB,.30*lift,-.26*back))
  }
 }
 if(t>=correct&&t<compare){
 const adjust=T.MathUtils.smootherstep(t,correct,centered)*(1-T.MathUtils.smootherstep(t,withdraw+delay,compare))
 left[0]+=(centerEstimate.x-work.x)*adjust
 left[2]+=(centerEstimate.z-work.z)*adjust
 }
 if(t>=realLift&&t<inspectReal)left[1]=vGrip+wristCurve(t)
 if(t>=setBack&&t<releaseReal+.92&&slick)left[1]=vGrip+stroke
 if(t>=releaseReal+.92&&t<releaseReal+2.19&&slick)left[1]=vGrip+stroke+(vReach[1]-vGrip-stroke)*smooth(t,releaseReal+.92,releaseReal+2.19)
 if(t>=loseAt&&t<releaseReal&&slick){
 const reaction=smooth(t,loseAt+.13,touchDown+.08)*(1-smooth(t,stableAt,releaseReal))
 head.rotation.x+=.143*reaction;head.rotation.z-=.045*reaction
 right[1]+=.082*reaction
 }
 const rt=trialTime(t);if(rt>=lift&&rt<withdraw){
 const local=rt<slip?rt-lift:cut+(rt-slip)/slow
 left[1]=gripY+riseAt(local)
 }
 if(short&&window.armJoin){
   const [time,local]=window.armJoin,prev=timing.find(k=>k.start+k.dt>=time)
   const a=T.MathUtils.smootherstep(time,prev.start,prev.start+prev.dt),b=T.MathUtils.smoothstep(local,0,.28)
   for(const [key,target] of [['left',left],['right',right]]){
    for(let j=0;j<3;j++)target[j]=T.MathUtils.lerp(T.MathUtils.lerp(prev.from[key][j],prev.to[key][j],a),target[j],b)
   }
 }
 if(short){
  // Sample in reel seconds. No previous-frame state, including when seeking.
  const clock=window.previewClock()
  const track=(arm,keys)=>{
   for(let i=1;i<keys.length;i++){
    const [a,A]=keys[i-1],[b,B]=keys[i]
    if(clock<a||clock>b)continue
    const u=smooth(clock,a,b)
    for(let j=0;j<3;j++)arm[j]=T.MathUtils.lerp(A[j],B[j],u)
    break
   }
  }
  // Clear the rack, approach the socket, then seat the drive.
  track(left,[[47.85,rest],[48.17,pose(next,.25,-.26)],[48.31,pose(next,.25)],[48.46625,pose(next)]])
  for(const [start,stop,land,reach] of [[32.48,34.17,36.56,37.08],[50.35,51.45,54.04,54.53]]){
   const check=[-.87,2.81,1.065]
   track(left,[[start,pose(next)],[start+.11,pose(next,.19)],[start+.32,check],[stop-(start>50?.32:.26),check],[stop,rest]])
   track(left,[[land-.08,rest],[land+.19,[-1.43,2.58,.93]],[reach,vPinch]])
  }
 }
 fold=T.MathUtils.smoothstep(bot.position.x,3,4.2)*(1-T.MathUtils.smoothstep(bot.position.z,1.79,2.29)); L.move(left[0],left[1]+.282,left[2]);Rgt.move(...right);palm.position.copy(Rgt.joint.position)
 flange.position.set(...left)
 ring.rotation.y=read('lock')*1.12
 for(let o of marks)o.material.emissive.set(read('lock')>.94?0x27ddce:0xff8436)
 for(let [o,x] of slides)o.position.x=x-Math.sign(x)*read('gap')
 const wrist=bot.localToWorld(vec(...left))
 // V1 is carried throughout this act. The adaptive gripper stays in its cradle.
 key.position.y=keyY-.026*read("press")
 tool.position.copy(spare);tool.rotation.y=0
 fabricate(third?(t<queue?sceneTime(t):t<sendV3?ship:t<pickV3?sceneTime(t):leave):t,read,wrist);exchange(t,read,wrist);swap.position.copy(t>=drop?dockA:wrist);swap.rotation.set(pi,t>=drop?-2*pi:bot.rotation.y,0,'YXZ')
 jaw.forEach(o=>o.rotation.z=0)
 carriers.forEach((o,i)=>o.position.x=(i?1:-1)*(.29-(t>=drop?0:read('gap'))))
 ball.position.copy(work);ball.position.y+=third?height3(t):t>=returnAt?partRise(t):t>=raise&&t<supported?Math.max(0,left[1]-gripY):ballHeight(trialTime(t),left)
 const rise=ball.position.y-work.y
 contactShade.material.opacity=.38*Math.exp(-8*rise)
 contactShade.scale.setScalar(1+rise)
 ball.quaternion.identity();placeBall(t)
 const checking=smooth(t,compareForce,compareForce+1.6)*(1-smooth(t,update,update+1.65)) + (smooth(t,open+1.5,inspect)*(1-smooth(t,inspect+1,conclusion)))+smooth(trialTime(t),withdraw+.28,withdraw+1.42)*(1-smooth(trialTime(t),withdraw+1.93,reflect))
 swap.rotation.y+=.39*checking
 flange.rotation.y=.39*checking
 const blink=Math.exp(-(((trialTime(t)-settled-.015)/.067)**2))
 for(let [eye,sy] of eyes)eye.scale.y=sy*(1-.81*Math.max(blink,slick?Math.exp(-(((t-touchDown)/.075)**2)):0))
}
// The old adaptive tool has its own storage stand, clear of the shuttle.
for(const o of [...S.children])if(o.isGroup&&o.children.length===23&&new T.Box3().setFromObject(o).getCenter(vec()).distanceTo(vec(5.83,2.06,3.93))<.15)S.remove(o)
const spare=vec(6.04,2.28,4.32)
for(const o of [...S.children])if(o.isMesh&&/^(Adapter|Lock slide|Locating pin|Latch|Dock light|Active dock)/.test(o.name)&&o.position.x>5.4&&o.position.z>3)S.remove(o)
for(const side of [-1,1]){
 block(S,navy,spare.x+.26*side,1.55,spare.z+.21,.1,.89,.095)
 block(S,steel,spare.x+.26*side,2.024,spare.z+.125,.115,.06,.22)
 // Reuse the two parking tabs already fitted to V1.
 for(const tab of swap.children)if(Math.abs(tab.position.x-side*.24)<.00001&&Math.abs(tab.position.y-.178)<.00001)tab.position.y=.186
}
const v2=group(S),inserts=group(S),pallet=group(S),sockets=[],layers=[],statusLeds=[]
v2.rotation.x=pi
collar(v2,.013,.148,.16,navy);collar(v2,-.106,.133,.08,steel)
solid(v2,navy,0,.107,0,.91,.164,.25,.023)
solid(v2,steel,0,.159,-.13,.85,.052,.032,.009)
const countLayers=40,footY=1.488,span=.544,dz=.218
const inner=y=>.416+Math.sqrt(.35**2-Math.min(.197,Math.abs(y-.20))**2)-.35
const outside=y=>.548-.019*T.MathUtils.smootherstep(y,.397,.52)
const inside=y=>y<.397?inner(y):inner(.397)+.103*T.MathUtils.smootherstep(y,.397,.50)
const centerOfBead=i=>{
 const y=span*(i+1)/countLayers
 return (outside(y)+inside(y))*.5
}
for(const side of [-1,1]){
 block(v2,steel,side*.24,.178,-.14,.125,.08,.136)
 const socket=group(v2);sockets.push([side,socket])
 solid(socket,0xb4c4e3,side*.395,.177,0,.40,.093,.207,.011)
 solid(socket,navy,side*.494,.196,0,.213,.104,.255,.014)
 statusLeds.push(solid(socket,0x7fbdff,side*.494,.194,-.132,.11,.024,.009,.003))
 const finger=group(inserts);finger.userData.side=side
 for(let i=0;i<countLayers;i++){
 const lo=span*i/countLayers,hi=span*(i+1)/countLayers
 const outer=outside,left=inside
 const shape=new T.Shape()
 shape.moveTo(left(lo),lo);shape.lineTo(outer(lo),lo);shape.lineTo(outer(hi),hi);shape.lineTo(left(hi),hi);shape.closePath()
 const geo=new T.ExtrudeGeometry(shape,{depth:dz,bevelEnabled:false})
 geo.translate(0,0,-dz/2)
 const mat=new T.MeshStandardMaterial({color:i%4===0?0x6693dc:0x88b5ef,roughness:.37,metalness:.23})
 const strip=new T.Mesh(geo,mat);strip.scale.x=side;strip.castShadow=true;strip.receiveShadow=true;finger.add(strip)
 layers.push({strip,side,i,lo,hi})
 }
}
const bedX=6.24,bedZ=-1.344
const nozzle=moving.find(([o])=>o.name==='Nozzle')[0]
const tip=moving.find(([o])=>!o.name)[0]
const beadLight=new T.Sprite(new T.SpriteMaterial(halo('#58efff',.8)))
beadLight.scale.setScalar(.72)
S.add(beadLight)
const tipY=new T.Box3().setFromObject(tip,true).min.y
const bed=S.getObjectByName('Bed'),baseBed=new T.Box3().setFromObject(bed,true).max.y
const stageParts=S.children.filter(o=>/^(Bed|Plate|Z nut|Lift arm)(\.|$)/.test(o.name)).map(o=>[o,o.position.y])
const rails=[],sleeves=[],unit=vec(0,0,1).applyQuaternion(feed.quaternion.clone().invert()).divide(feed.scale)
solid(pallet,navy,0,-.047,0,1.32,.094,.332,.022)
solid(pallet,0xc7d8f3,0,-.013,0,1.26,.026,.316,.007)
solid(pallet,0x6bf0db,0,-.05,.167,.62,.014,.012,.003)
for(const f of [-1,1]){
 block(S,steel,bedX+f*.41,1.105,3.34,.085,.082,.11)
 rails.push(block(S,steel,bedX+f*.41,1.193,0,.085,.108,1))
 sleeves.push(block(S,navy,0,1.198,dockB.z+f*.116,1,.098,.072))
 block(S,steel,5.45,1.127,dockB.z+f*.116,1.86,.04,.072)
}
// Compact transverse lift mounted to the shuttle.
const liftJack=block(S,steel,0,0,0,.6,1,.27)
const nozzleHome=nozzle.position.clone()
const gantry=S.children.filter(o=>/^(Rod|Carriage)(\.|$)/.test(o.name)||(!o.name&&o.position.y>1.98&&o.position.y<2.4&&Math.abs(o.position.z+1.5)<.05)).map(o=>[o,o.position.z])
const retired=inserts.clone(),tray2=pallet.clone()
S.add(retired,tray2)
for(const f of retired.children)for(const mesh of f.children)mesh.material=mesh.material.clone()
for(const f of [-1,1])block(S,steel,bedX+f*.41,1.193,3.73,.085,.108,.8)
const tread=[]
for(const {strip,i,lo,hi,side} of layers){
 if(hi>.397)continue
 const shape=new T.Shape()
 shape.moveTo(inside(lo),lo);for(const [y,w] of [[lo,.044],[hi,.044],[hi,0]])shape.lineTo(inside(y)+w,y)
 const geo=new T.ExtrudeGeometry(shape,{depth:dz+.003,bevelEnabled:false})
 geo.translate(0,0,-(dz+.003)/2)
 const band=new T.Mesh(geo,new T.MeshStandardMaterial({color:i%3===0?0x116965:0x43dfba,roughness:.9}))
 strip.add(band);tread.push(band)
}
let printedVersion=null
function exchange(x,read,wrist){
 if(printedVersion!==third){
 printedVersion=third
 retired.visible=third;tray2.visible=third
 for(const b of tread)b.visible=third
 for(const {strip,i} of layers)strip.material.color.setHex(third?(i%4?0x609fc2:0x43729e):(i%4?0x88b5ef:0x6693dc))
 }
 if(!third)return
 const resetBed=1-smooth(x,redesign,redesign+2.7)
 if(resetBed>0){
 const delta=(1.341-(baseBed+.094))-.39
 for(const [o] of stageParts)o.position.y+=delta*resetBed
 pallet.position.y+=delta*resetBed
 }
 const attached=x<parked||x>=test3(take),oldOn=x<offV2,newOn=x>=sendV3+latched-ship
 const y=attached?bot.rotation.y:0,g=attached?controlledGap(x,read('gap')):0
 v2.position.copy(attached?wrist:dockB);v2.rotation.set(pi,y,0,'YXZ')
 for(const [side,socket] of sockets)socket.position.x=-side*g
 const raise=smooth(x,unloadV2,unloadV2+1.16)-smooth(x,offV2,offV2+1.16)
 const slide=smooth(x,offV2+1.16,offV2+3.24)
 tray2.position.set(dockB.x+(bedX-dockB.x)*slide,1.341+raise*(footY-1.341),dockB.z+.46*smooth(x,offV2+3.24,sendV3))
 if(raise>0){liftJack.visible=true;liftJack.position.set(dockB.x,1.246+raise*(footY-1.341)/2,dockB.z);liftJack.scale.y=.002+raise*(footY-1.341)}
 for(const [parts,on] of [[retired,oldOn],[inserts,newOn]]){
 parts.rotation.y=on?y:0
 parts.position.copy(on?v2.position:parts===retired?tray2.position:pallet.position)
 if(on)parts.position.y-=2.28-footY
 for(const f of parts.children)f.position.x=on?-f.userData.side*g:0
 }
 for(const led of statusLeds)led.material.emissive.set(oldOn||newOn?0x24d7b8:0xff964b)
}

let lastDeposited=-1
function fabricate(t,read,wrist){
 const q=T.MathUtils.clamp((t-buildAt)/(built-buildAt),0,1)
 const h=q*countLayers,layer=Math.min(countLayers-1,Math.floor(h)),f=h-layer
 const direction=layer%2===0?1:-1
 const c=centerOfBead(layer),prior=centerOfBead(Math.max(0,layer-1))
 const entry=smooth(f,0,.095),leftPass=smooth(f,.095,.262),rightPass=smooth(f,.826,.993)
 // The carriage reverses on alternate layers. Feed is stopped during the traverse.
 const scanX=direction*(prior+(c-prior)*entry-2*c*smooth(f,.262,.826))
 const scanZ=dz*(leftPass-rightPass-.5)
 const park=smooth(t,built+.22,built+1.46),ready=smooth(t,start+.32,buildAt)
 const dx=(bedX+scanX-nozzleHome.x)*ready*(1-park)
 const zd=(bedZ-nozzleHome.z+scanZ)*ready*(1-park)
 for(const [o,x] of moving){if(o.userData.zBase===undefined)o.userData.zBase=o.position.z;o.position.x=x+dx;o.position.z=o.userData.zBase+zd}
 for(const [o,z] of gantry)o.position.z=z+zd
 if(feed.userData.dx!==dx||feed.userData.dz!==zd){
 for(let i=0;i<positions.count;i++)for(let j=0;j<3;j++)positions.array[3*i+j]=original[3*i+j]+weights[i]*(dx*dir.getComponent(j)+zd*unit.getComponent(j))
 positions.needsUpdate=true;feed.userData.dx=dx;feed.userData.dz=zd
 }
 beadLight.visible=t>=buildAt&&t<built
 if(beadLight.visible){
  beadLight.position.set(bedX+scanX,tipY+.03,bedZ+scanZ+.12)
  beadLight.material.opacity=.45+.35*(leftPass-rightPass)**2
 }
 const land=baseBed+.094,finish=smooth(t,built,built+1.21),liftTray=smooth(t,built+1.58,ship)
 const tableY=land+(tipY-land)*ready-span*(layer+entry)/countLayers-(tipY-span-land)*finish+(1.341-land)*liftTray
 const departRail=smooth(t,ship,across),shiftTray=smooth(t,across,fitAt),liftPads=smooth(t,fitAt,fitAt+1.16)-smooth(t,latched,latched+1.13)
 const x=bedX+(dockB.x-bedX)*shiftTray,z=bedZ+(dockB.z-bedZ)*departRail
 pallet.position.set(x,tableY+liftPads*(footY-1.341),z)
 for(const [o,y] of stageParts)o.position.y=y+tableY-land-.39*smooth(t,ship+1.55,across)
 const ext=(third?smooth(now3,unloadV2,offV2):smooth(t,built+1.65,ship+.82))*(1-smooth(t,latched,leave))
 for(const o of rails){o.visible=ext>.001;o.scale.z=3.766*ext;o.position.z=3.39-o.scale.z/2}
 for(const o of sleeves){o.position.x=5.53;o.visible=true;o.scale.x=2.64}
 liftJack.visible=liftPads>0;liftJack.position.set(x,1.246+.5*liftPads*(footY-1.341),dockB.z);liftJack.scale.y=.002+liftPads*(footY-1.341)
 v2.position.copy(t>=take?wrist:dockB)
 v2.rotation.set(pi,t>=take?bot.rotation.y:0,0,'YXZ')
 inserts.rotation.y=t>=take?bot.rotation.y:0
 const separation=realGap(t,read('gap'))
 inserts.position.copy(t>=latched?v2.position:pallet.position)
 if(t>=latched)inserts.position.y-=2.28-footY
 for(const [side,socket] of sockets)socket.position.x=t>=take?-side*separation:0
 for(const part of inserts.children)part.position.x=t>=take?-part.userData.side*separation:0
 if(h!==lastDeposited){
 lastDeposited=h
 for(const {strip,side,i} of layers){
 const first=side===(i%2?-1:1)
 const progress=i<layer?1:i>layer?0:first?leftPass:rightPass
 strip.visible=progress>0
 strip.scale.z=Math.max(.00001,progress)
 strip.position.z=(first?-1:1)*dz*.5*(1-progress)
 strip.material.emissive.set(progress>0&&progress<1?0x28bbd6:0)
 }
 }
 for(const led of statusLeds)led.material.emissive.set(t>=latched?0x24d7b8:0x384a85)
 showLatch(now3,read('lock'))
 button.position.y=1.84-.026*read('print');button.material.emissive.set(t>=start&&t<ship?0x38d3af:0)
}

const inputs={Language:true,RGB:true,Depth:true,Scale:true,Touch:true}
// Lowest sphere center supported by the original liner and presence sensor.
function seatHeight(){
 // Find the first contact as the sphere approaches vertically. The closest
 // point can lie inside a face or along an edge, not only at a vertex.
 const faces=[],p=vec(),nearest=vec(),radius=.35
 for(const name of ['Seat liner','Seat rim','Presence sensor']){
 const obj=S.getObjectByName(name),g=obj.geometry,pos=g.attributes.position
 obj.updateWorldMatrix(true,false)
 const vertex=i=>vec().fromBufferAttribute(pos,g.index?g.index.getX(i):i).applyMatrix4(obj.matrixWorld)
 for(let i=0;i<(g.index?g.index.count:pos.count);i+=3){
 const face=new T.Triangle(vertex(i),vertex(i+1),vertex(i+2))
 if(face.getArea()>1e-12)faces.push(face)
 }}
 let lo=1.06,hi=flatY
 for(let i=0;i<24;i++){
 p.set(hub,(lo+hi)/2,depth)
 if(faces.some(face=>face.closestPointToPoint(p,nearest).distanceToSquared(p)<radius*radius))lo=p.y
 else hi=p.y
 }
 return hi
}
const supportY=seatHeight()
function sink(t){return (flatY-supportY)*smooth(t,easeOut,down3)}
// Project the sphere onto each sloped facet, including the bottom edge.
// A single unloaded stroke. Use the existing V2 travel limit and soften the apex.
function previewJawCheck(q){
 const phase=Math.min(1,Math.max(0,q))
 return .102*T.MathUtils.smoothstep(Math.min(phase,1-phase),0,.415)
}
function controlledGap(x,g){
 if(window.previewActive?.()&&x>=test3(take)&&x<test3(returnAt)){
  const q=T.MathUtils.clamp((window.previewClock()-50.69)/.33,0,1)
  return previewJawCheck(q)
 }
 if(x<test3(squeezeAt)||x>=clearSeat)return g
 const dy=sink(x)
 let limit=1
 for(let i=0;i<countLayers;i++){
 const a=i*span/countLayers,b=(i+1)*span/countLayers,k=(inside(b)-inside(a))/(b-a)
 const y=T.MathUtils.clamp(.20-dy-.35*k/Math.hypot(1,k),a,b)
 const h=y-.20+dy
 if(Math.abs(h)<.35)limit=Math.min(limit,inside(a)+k*(y-a)-Math.sqrt(.35**2-h*h)-.0000002)
 }
 if(x<test3(contactAt))return g+(limit-.0658)*smooth(x,test3(squeezeAt),test3(contactAt))
 return limit+(-.068-limit)*smooth(x,down3,clearSeat)
}
function placeBall(x){
 if(x<carry)return
 if(x>=down3)ball.position.copy(seat)
 else {ball.position.copy(v2.position);ball.position.y-=.592+sink(x)}
 contactShade.material.opacity*=1-smooth(x,carry,carry+.4)
 ball.quaternion.setFromAxisAngle(vec(0,1,0),bot.rotation.y+4*pi)
}
function assemblyView(x,mobile){
 const wide=smooth(x,carry,swing+.7),follow=smooth(x,swing,approachSeat+.6),close=smooth(x,approachSeat,descend+1.28)
 const inspect=smooth(x,clearSeat+.7,verifySeat+1.35)
 const turning=smooth(x,swing-.8,transport-.28)*(1-smooth(x,steer,approachSeat))
 const focus=vec(bot.position.x+.15,2.04,bot.position.z+.88)
 focus.lerp(ball.position,.38*turning)
 target.lerp(focus,wide)
 target.lerp(vec(hub,1.88-.385*smooth(x,descend,easeOut),depth),close)
 target.lerp(vec(.73,1.97,3.35),inspect)
 a+=(-.32-a)*wide+.54*follow+.17*close-.22*inspect+.69*turning
 b+=(.44-b)*wide-.18*close+.13*inspect+.105*turning
 extent+=((mobile?5.22:5.81)-extent)*wide
 extent+=((mobile?2.28:3.03)-extent)*close
 extent+=((mobile?4.25:4.98)-extent)*inspect
}
function assemblyFrame(x){
 const q=smooth(x,carry,swing)*(1-smooth(x,descend+.3,easeOut))
 dest.material.color.setHex(x>=down3?mint:sky)
 const guide=smooth(x,approachSeat+.35,approachSeat+1.38)*(1-smooth(x,descend,descend+1.25))
 aim.position.set(ball.position.x,1.078,ball.position.z)
 aim.material.color.setHex(x>=descend-.26?mint:amber)
 fade(aim,.85*guide)
 fade(dest,.8*q+.86*smooth(x,clearSeat,clearSeat+1.1)*(1-smooth(x,verifySeat,logAt+1)))
 const phase=[swing,transport,approachSeat,descend,easeOut,down3,clearSeat,verifySeat,logAt,saved].filter(v=>x>=v).length
 const index=Number(x>=logAt+3.25)+Number(x>=logAt+6.5)
 const label=['Clearance','Turn','Carry','Align','Lower','Seat','Release','Inspect','Fit confirmed','Experience','Next trial'][phase]
 let line=['Raise the sphere above the other parts.','Turn toward the matching seat.','Keep the sphere level during transport.','Center the sphere over the opening.','Slow down near the rim.','Guide the sphere in as the pads open.','Release the supported sphere.','Withdraw and check that the sphere stays put.','The 24 g sphere is seated.', ['V1 slipped. Curve the pads.','V2 slipped. Add tread.',slick?'V3 held on slick. Part seated.':'V3 held on dry. Part seated.'][index],'Reuse V3 next time. Retest on a new surface.'][phase]
 if(x>=swing-1.8&&x<swing)line='Back away before turning.'
 const dx=1000*.020/.35*Math.hypot(ball.position.x-hub,ball.position.z-depth)
 const dz=(ball.position.y-supportY)*20/.35
 const note=['V3 · 0.25 N per pad','Ø 40 mm · Target seat','Stable grip · 24 g','Offset  '+dx.toFixed(1)+' mm','Height above seat  '+dz.toFixed(1)+' mm','Final travel  '+dz.toFixed(1)+' mm','Load transferred','Position check','✓  Seated · '+(slick?'Slick':'Dry')][phase]
 // Only uninterrupted playback through the lift and release counts as a trial.
 if(x>=verifySeat&&liveFit===slick&&playingStep){
 lessonLog.add(slick?'Slick':'Dry')
 liveFit=null
 }
 const results=lessonLog.size===2?'Both surfaces':(slick?'Slick':'Dry')
 if(phase===10){
 line=lessonLog.size===2?'V3 worked on both surfaces. Retest new materials.':'Keep V3 for '+(slick?'slick':'dry')+' parts. Test other surfaces.'

 }
 const data=phase<9?'<div class="gapInfo">'+note+'</div>':phase===9?lessonStrip(index):'<div class="gapInfo"><button id="recap">Review ✓</button><button id="againFit">Replay fit</button><button id="redo3">Replay V3</button></div>'
 let notes=['Clear the other parts before turning.','The jaws and sphere rotate together.','The load stays fixed relative to the pads.','Compare the part and seat axes.','Leave room for both fingertips.','The curved tips guide the last 8.5 mm.','The seat now carries the load.','Check the center after the jaws withdraw.','No movement after the pads withdraw.', ['Flat contacts slipped.','Curvature alone did not prevent slip.','Record the lining, surface and grip force.'][index],'Fit confirmed. Retest on new surfaces.']
 if(phase===10) notes[10]=results+' · 24 g held at 0.25 N per pad.'
 if(phase===9)notes[phase]=['V1 · Centered, still slipping.','V2 · Dry model, slick part.','V3 · '+(slick?'Slick':'Dry')+' held at 0.25 N per pad.'][index]
 if(x>=swing-1.8&&x<swing)notes[phase]=line
 if(x>=steer&&x<approachSeat)notes[phase]=line='Turn in and approach the seat.'
 describe(phase===9?'Experience  /  V'+(index+1):'V3  /  '+label,observer?notes[phase]:line,'assembly'+phase+data,data)
}
$('evidence').addEventListener('click',e=>{if(e.target.id==='againFit'){fadeTrial();pause(false);show(test3(station))}})
const lessonLog=new Set()
let liveFit=null,playingStep=false
function lessonStrip(index){
 const names=['Flat','Curved','Tread']
 return '<div class="lessons">'+names.map((name,i)=>{
 const edge=i?'M6 5Q12 12 6 19':'M8 5V19'
 const grip=(i===2?'<path d="M6 6h5M8 10h4M8 14h4M6 18h5" stroke="#128f79" stroke-width="1.8"/>':'')+'<path d="'+edge+'" stroke="'+(i===2?'#128f79':'#6483b0')+'" stroke-width="3.4" stroke-linecap="round" fill="none"/>'
 return '<button data-version="'+i+'" aria-pressed="'+(i===index)+'"><svg viewBox="0 0 30 24" width="26" height="21"><circle cx="15" cy="12" r="5.2" fill="#ee9845"/>'+grip+'<g transform="translate(30 0) scale(-1 1)">'+grip+'</g></svg>V'+(i+1)+' · '+name+'</button>'
 }).join('<i>→</i>')+'</div>'
}
$('evidence').addEventListener('click',e=>{
 const item=e.target.closest('[data-version]')
 if(item){pause(true);show(logAt+Number(item.dataset.version)*3.25+.45)}
 if(e.target.id==='recap'){pause(false);show(logAt)}
})

const seat=vec(hub,supportY,depth),centers=[vec(-5.441,1.4575,3.97),vec(-4.014,1.4415,3.97),work,vec(-1.16,1.3715,3.97)]
const sky=0x66d6ff,mint=0x43e1c3,amber=0xff9756,lilac=0x958bff
const smooth=(x,l,h)=>T.MathUtils.smootherstep(x,l,h)
const blue='#406497',cyan='#198575'
const fx=group(S)
function line(points,color,width=.009,loop=false){
 const path=new T.CatmullRomCurve3(points,loop)
 const o=new T.Mesh(new T.TubeGeometry(path,Math.max(36,points.length*2),width,5,loop),new T.MeshBasicMaterial({color,transparent:true,depthWrite:false}))
 fx.add(o);return o
}
function circle(p,r,color,width=.012,vertical=false){
 const o=line(Array.from({length:64},(_,i)=>{let d=i*pi/32;return vec(Math.cos(d)*r,vertical?Math.sin(d)*r:0,vertical?0:Math.sin(d)*r)}),color,width,true)
 o.position.copy(p);return o
}
function fade(o,v){o.visible=v>.002;o.material.opacity=v}
const dest=circle(vec(.533,1.067,4.159),.412,sky,.02)
const aim=circle(vec(),.35,amber,.009)
aim.visible=false
const path=[work.clone(),work.clone().add(vec(0,.95,0)),vec(-1.72,2.62,4.07),vec(-.02,2.52,4.16),vec(.533,2.06,4.159),seat]
const route=new T.CatmullRomCurve3(path),dots=group(fx)
for(let j=0;j<=40;j++){
 let o=new T.Mesh(new T.SphereGeometry(.022,8,6),new T.MeshBasicMaterial({color:0x7a68e4,transparent:true}))
 o.position.copy(route.getPointAt(j/40));dots.add(o)
}
function net(p,color){
 const o=new T.Mesh(new T.SphereGeometry(.353,18,12),new T.MeshBasicMaterial({color,wireframe:true,transparent:true,depthWrite:false}))
 o.position.copy(p);fx.add(o);return o
}
const ghost=net(work,lilac)
const shell=new T.Mesh(new T.SphereGeometry(.35,48,32),new T.MeshPhongMaterial({color:0xc1b7ff,transparent:true,depthWrite:false}))
fx.add(shell)
const outline=circle(seat,.36,sky,.011,true)
const drawings=centers.map((c,i)=>{
 const base=circle(vec(c.x,1.103,c.z),.53,sky,.021)
 const template=net(c,sky)
 const src=S.children.find(o=>o.isMesh&&o.position.distanceTo(c)<.015)
 const border=src.clone();border.material=new T.MeshBasicMaterial({side:T.BackSide,color:sky,transparent:true,depthWrite:false})
 border.scale.multiplyScalar(1.065);fx.add(border)
 const rim=circle(c,.357,sky,.012,true)
 const tag=document.createElement('div');tag.className='tag';$('float').appendChild(tag)
 return {c,base,border,template,rim,tag,i}
})
const seatTag=document.createElement('div');seatTag.className='tag';$('float').appendChild(seatTag)
const readouts=[1,2].map(i=>S.children.find(o=>o.material?.map?.image===labels[i].canvas))
const objects=centers.map(c=>S.children.find(o=>o.isMesh&&o.position.distanceTo(c)<.015))
if(objects.some(o=>!o))throw Error('Missing sample')
S.updateMatrixWorld()
// Sample the actual meshes from the docked robot's viewpoint. Each depth ray retains its nearest hit.
const originEye=vec(-1.52,3.36,2.52),raycaster=new T.Raycaster
const clouds=objects.map((item,i)=>{
 let samples=[],verts=[],rgb=[],depth=[],c=centers[i],fwd=c.clone().sub(originEye).normalize(),side=fwd.clone().cross(vec(0,1,0)).normalize(),up=side.clone().cross(fwd).normalize()
 for(let ix=-18;ix<=18;ix++)for(let iy=-18;iy<=18;iy++){
 let d=c.clone().addScaledVector(side,ix*.032).addScaledVector(up,iy*.032).sub(originEye).normalize()
 raycaster.set(originEye,d)
 let hit=raycaster.intersectObjects(objects,false)[0]
 if(hit?.object!==item)continue
 let pt=hit.point.clone().addScaledVector(d,-.016)
 verts.push(...pt.toArray())
 let v=T.MathUtils.clamp((hit.distance-1.5)/3.2,0,1)
 samples.push([ix,iy,v,hit.distance-c.distanceTo(originEye)])
 depth.push(...new T.Color(0x76ffef).lerp(new T.Color(0x4078fd),v).toArray())
 rgb.push(...new T.Color([0x7fafff,0xffce7c,0xffce7c,0xf6bcff][i]).toArray())
 }
 let g=new T.BufferGeometry()
 for(let [n,arr] of [['position',verts],['color',depth]])g.setAttribute(n,new T.Float32BufferAttribute(arr,3))
 let o=new T.Points(g,new T.PointsMaterial({size:2.9,sizeAttenuation:false,vertexColors:true,transparent:true,depthWrite:false}))
 fx.add(o)
 const back=new T.Points(g,new T.PointsMaterial({size:2.35,vertexColors:true,sizeAttenuation:false,transparent:true,depthTest:false,depthWrite:false}))
 back.renderOrder=3;fx.add(back);return {o,back,rgb,depth,samples}
})
const sweep=line([vec(0,1.13,0),vec(0,1.86,0)],sky,.011)
const scanPlane=new T.Mesh(new T.PlaneGeometry(1.17,.91),new T.MeshBasicMaterial({color:sky,transparent:true,side:T.DoubleSide,depthWrite:false}))
scanPlane.rotation.y=H;fx.add(scanPlane)
// Sensor strips show only the evidence exposed by the selected inputs.
function strip(depth){
 let q=cv(384,126)
 q.fillStyle='#233952';q.fillRect(0,0,384,126)
 for(let i=0;i<4;i++){
 for(let [x,y,z,h] of clouds[i].samples){
 let color=depth?new T.Color(0x7fffee).lerp(new T.Color(0x4052ef),z):new T.Color([0x7289e2,0xff9c36,0xff9c36,0xf3b5ff][i])
 color.multiplyScalar(.73-h*.94)
 q.fillStyle='#'+color.getHexString()
 q.fillRect(46+96*i+x*2.48,62-y*2.48,3.1,3.1)
 }
 }
 q.canvas.className='sensor';return q.canvas
}
const rgbStrip=strip(false),depthStrip=strip(true)
window.motion={attempt,closing,contact,lift,slip,free,impact,settled,withdraw,learn,pads,carriers,poseAt,end,ball,L,Rgt,swap,tool,head};let info='',tags=[],blocked='',lastScale=null
let headerStep='',headerLine=''
function writeHeading(stage,text){headerStep=stage;headerLine=text}
function commitHeading(){
 if($('step').textContent!==headerStep)$('step').textContent=headerStep
 if($('caption').textContent!==headerLine)$('caption').textContent=headerLine
}
function describe(stage,text,id,content){
 writeHeading(stage,text)
 if(info===id)return;info=id
 $('evidence').innerHTML=content
 if($('rgbSlot'))$('rgbSlot').appendChild(rgbStrip)
 if($('depthSlot'))$('depthSlot').appendChild(depthStrip)
}
function tag(o,p,txt,kind=''){
 tags.push({o,p,txt,kind})
}
const cuts=[0,1].map(i=>{
 const q=cv(256,256)
 q.fillStyle='#ffcb78';q.beginPath();q.arc(128,128,126,0,7);q.fill()
 q.strokeStyle='#ed913a';q.lineWidth=3
 for(let j=0;j<256;j+=12){q.beginPath();q.moveTo(j,0);q.lineTo(j-256,256);q.stroke()}
 if(i){q.fillStyle='#344561';q.beginPath();q.arc(128,128,99,0,7);q.fill()}
 const obj=new T.Mesh(new T.CircleGeometry(.339,64),new T.MeshBasicMaterial({map:map(q)}));fx.add(obj);return obj
})
const allTags=[seatTag,...drawings.map(d=>d.tag)]
const links=document.createElementNS('http://www.w3.org/2000/svg','svg')
$('float').prepend(links);links.style.cssText='position:absolute;width:100%;height:100%'
const leaders=allTags.map(()=>{let l=document.createElementNS(links.namespaceURI,'line');links.append(l);l.setAttribute('stroke','#405978');l.setAttribute('stroke-opacity','.7');l.setAttribute('stroke-width','1.2');return l})
$('bar').append($('cross'))
const labelSize=new Map()
window.addEventListener('resize',()=>labelSize.clear())
// Canvas labels need repainting after a G4 change, even when playback is paused.
async function refreshLabFont(){
 const family=getComputedStyle(document.body).fontFamily
 await document.fonts.load('600 16px '+family)
 if(family!==getComputedStyle(document.body).fontFamily)return
 labFont=family
 fontRevision++
 labelSize.clear()
 const texture=dimensionBoard.material.map
 texture.image=drawLabBlueprint(false).canvas
 texture.needsUpdate=true
 for(const label of labels)label.font='bold 77px '+labFont
 scheduleView()
}
document.fonts.ready.then(refreshLabFont)
new MutationObserver(refreshLabFont).observe(document.documentElement,{attributes:true,attributeFilter:['data-g4']})
// One projected cue at a time. Always derive it from the pose, including seeks.
const cueLayer=document.createElement('canvas')
cueLayer.style.cssText='pointer-events:none;left:0;display:none'
cueLayer.setAttribute('aria-hidden','true')
C.after(cueLayer)
const ink=cueLayer.getContext('2d')
function localEvent(x){
 const v3=x>=redesign
 const preview=window.previewActive?.(), detail=!preview&&!storyMode
 const blue='#8de2ff',mint='#65f4cb',amber='#ffbb74'
 const fade=(a,b)=>smooth(x,a,a+.18)*(1-smooth(x,b-.28,b))
 const joint=()=>latchBand.getWorldPosition(vec())
 // During the compressed second transfer, hold one rack cue across
 // the automated tray cycle. Use the same wrist icon and colors as V2.
 if(preview&&v3&&x>=parkV2&&x<test3(crossRoom)){
  const beat=(window.previewClock()-48.15)*1.6/2.2
  if(beat<.10||beat>=2.34)return
  const closing=x>=secure,closed=x>=test3(take)
  const unlocked=x>=parked&&!closing
  const value=closing?smooth(x,secure,test3(take)):1-smooth(x,unbolt,parked)
  const word=unlocked?smooth(beat,.4,.51)*(1-smooth(beat,1.15,1.32)):
   closed?smooth(beat,1.60,1.69)*(1-smooth(beat,2.22,2.34)):0
  const opacity=smooth(beat,.1,.23)*(1-smooth(beat,2.19,2.34))
  const mark=unlocked?dockB.clone():joint()
  return [mark,word>0?(unlocked?'Unlocked':'Locked'):'',closed?mint:beat>=1.32?blue:amber,value,'lock',opacity,word]
 }
 const carrier=()=>pallet.getWorldPosition(vec()).add(vec(0,.29,0))
 // In the reel the last source-time samples can be less than one frame apart.
 // Fade all cue elements together in playback seconds, including on seek.
 const cueFade=(a,b,ramp=.12,tail=.20)=>{
  const t=window.previewClock()
  return T.MathUtils.smoothstep(t,a,a+ramp)*(1-T.MathUtils.smoothstep(t,b-tail,b))
 }
 const start=v3?at3(buildAt):buildAt,endPrint=v3?at3(built):built
 if(x>=start&&x<endPrint+1.35){
  const p=Math.min(1,(x-start)/(endPrint-start))
  return [carrier(),detail?(p===1?'Printed':'Print '+Math.floor(p*100)+'%'):'',p===1?mint:blue,p,'print',preview?cueFade(v3?46.50:27.25,v3?47.43:28.30):fade(start,endPrint+1.35)]
 }
 const feedAt=v3?sendV3:ship,seatAt=feedAt+fitAt-ship,clip=feedAt+latched-ship
 if(x>=feedAt&&x<clip+1.12){
  const done=x>=clip
  return [carrier(),detail?(done?'Fitted':x<seatAt?'Transfer':'Fit pads'):'',done?mint:blue,Math.min(1,(x-feedAt)/(clip-feedAt)),'pads',preview&&!v3?cueFade(28.43,28.93,.10,.15):fade(feedAt,clip+1.12)]
 }
 if(v3&&x>=unloadV2&&x<offV2+2.6)
  return [tray2.getWorldPosition(vec()).add(vec(0,.3,0)),detail?(x<offV2?'Release':'Pads off'):'',amber,Math.min(1,(x-unloadV2)/(offV2-unloadV2)),'pads',fade(unloadV2,offV2+2.6)]
 const openAt=v3?unbolt:releaseAt,free=v3?parked:drop,lock=v3?secure:lockAt,done=v3?test3(take):take
 // Sample the reveal from source time so scrubbing never restarts a tween.
 const endOpen=v3?free+1.4:lock
 const wordEnd=v3?endOpen:detail?free+1.90:preview?lock-.24:lock-.8
 const finish=done+(preview?1.28:1.58)
 if(x>=openAt-.15&&x<endOpen){
  const p=1-smooth(x,openAt,free)
  const word=smooth(x,free,free+(preview?.26:.18))*(1-smooth(x,wordEnd-(preview?.44:.23),wordEnd))
  const opacity=fade(openAt-.15,v3?endOpen:finish)
  return [joint(),word>0?'Unlocked':'',!v3&&x>=lock-.24?blue:amber,p,'lock',opacity,word]
 }
 if(x>=(v3?lock-1.47:lock)&&x<finish){
  const p=smooth(x,lock,done)
  const word=smooth(x,done,done+.16)*(1-smooth(x,finish-.18,finish))
  return [joint(),word>0?'Locked':'',x<done?blue:mint,p,'lock',fade(v3?lock-1.47:openAt-.15,finish),word]
 }
 for(const [loss,stop] of [[slip,settled],[slip+delay,settled+delay],[loseAt,stableAt]]){
  if(x<loss||x>stop+1.18)continue
  if(loss===loseAt&&(!physical||!slick))return
  return [ball.getWorldPosition(vec()),'Slip',amber,1,'slip',preview&&loss===loseAt?smooth(x,loss,loss+.18)*(1-smooth(x,stop+.35,stop+1.1)):preview?smooth(x,loss,loss+.18)*(1-smooth(window.previewClock(),loss===slip?10.9:13.8,loss===slip?11.15:14.05)):fade(loss,stop+1.18)]
 }
}
function drawLocal(w,h,px){
 const event=localEvent(now3)
 const hide=()=>{cueLayer.style.display='none'}
 if(!event)return hide()
 const [point,text,color,p,type,opacity]=event
 const pos=point.project(cam), x=(pos.x+1)*w/2,y=(1-pos.y)*h/2
 if(Math.abs(pos.z)>1||x<6||x>w-6||y<6||y>h-6)return hide()
 const compact=w<=520||(w<=1024&&h<270&&matchMedia('(pointer:coarse)').matches)
 const s=Math.max(compact ? .92 : .8,Math.min(1.18,w/860)), d=Math.min(2,devicePixelRatio||1)
 const r=Math.max(10*s,px*(type==='slip'?.43:type==='lock'?.27:.55))
 const g=ink
 if(cueLayer.width!==Math.round(w*d)||cueLayer.height!==Math.round(h*d)){
  cueLayer.width=Math.round(w*d);cueLayer.height=Math.round(h*d)
 }
 cueLayer.style.display='block'

 g.setTransform(d,0,0,d,0,0);g.clearRect(0,0,w,h)
 g.save();g.globalAlpha=opacity;g.lineCap='round';g.lineJoin='round'
 g.font='650 '+13*s+'px '+labFont
 const lockCue=type==="lock", reveal=event[6]??1
 if(lockCue)g.font="650 "+Math.max(11.5,13*s)+"px "+labFont
 let width=text?Math.ceil(g.measureText(text).width+30*s):20*s,height=text?23*s:20*s
 const side=type==='slip'||type==='lock'?-1:1
 const line=(stroke,size)=>{g.strokeStyle=stroke;g.lineWidth=size;g.stroke()}
 const dark=compact?'rgba(18,42,65,.95)':'rgba(24,51,76,.86)'
 const hx=head.getWorldPosition(vec()).project(cam),screen=displayCAD.getWorldPosition(vec()).project(cam)
 const faceX=(hx.x+1)*w/2,faceY=(1-hx.y)*h/2
 const clamp=T.MathUtils.clamp
 // Slide along a preferred side rather than switching sides during motion.
 const margin=width/2+5
 let cx=x+side*(r+width/2+11*s),cy=y-r-16*s
 if(type==='lock'||type==='slip')cx=Math.min(cx,faceX-1.18*px-margin)
 cx=clamp(cx,margin,w-margin)
 // Ease out of protected areas over a small screen-space margin.
 const clearance=Math.max(12*s,px*.45)
 const avoid=(gap)=>1-smooth(gap,0,clearance)
 const faceWeight=avoid(Math.abs(cx-faceX)-1.16*px-margin)*avoid(Math.abs(cy-faceY)-1.08*px-height/2)
 cy+=faceWeight*Math.min(0,faceY-1.1*px-height/2-cy)
 if(type!=='slip'){
  const screenWeight=avoid(Math.abs(cx-(screen.x+1)*w/2)-2.12*px-margin)
  cy+=screenWeight*Math.max(0,(1-screen.y)*h/2+1.38*px+height/2-cy)
 }
 cy=clamp(cy,height/2+h*.055,h-height/2-h*.06)
 // Anchor to the rack, not to the changing word width. Only the ring tracks the wrist.
 if(lockCue){
  const fixed=dockA.clone().project(cam)
  const reserve=g.measureText("Unlocked").width+32*s
  cx=clamp((fixed.x+1)*w/2-r-18*s,reserve+6,w-16*s)
  cy=clamp((1-fixed.y)*h/2-.45*px,18*s,h-18*s)
  height=24*s
  width=height+(g.measureText(text).width+7*s)*reveal
 }
 const angle=Math.atan2(cy-y,cx-x)
 g.beginPath()
 if(lockCue){
  // Keep the leader below the visor as the wrist moves between sockets.
  const low=Math.max(y,faceY+1.02*px)
  const dy=Math.min(.85*r,low-y)
  const edge=x-Math.sqrt(r*r-dy*dy)
  g.moveTo(cx,cy);g.lineTo(cx+Math.max(0,edge-cx)*.52,low);g.lineTo(edge,y+dy)
 }else{g.moveTo(x+r*Math.cos(angle),y+r*Math.sin(angle));g.lineTo(cx,cy)}
 line('#254961b0',2.4*s);line(color,1.15*s)
 g.beginPath();g.arc(x,y,r,0,2*pi);line(compact?'#15334cce':'#15334c9c',(compact?3.5:3)*s)
 g.beginPath();g.arc(x,y,r,-pi/2,-pi/2+2*pi*Math.max(.035,p));line(color,(compact?2:1.8)*s)
 if(lockCue){
  g.translate(cx,cy)
  g.fillStyle=dark;g.beginPath();g.roundRect(height/2-width,-height/2,width,height,height/2);g.fill()
  if(text){
   g.save();g.clip();g.globalAlpha*=smooth(reveal,.25,1)
   g.fillStyle='white';g.textAlign='right';g.textBaseline='middle'
   g.fillText(text,-height/2+1*s,.35*s);g.restore()
  }
  g.scale(s,s);g.beginPath()
 }else{
 g.translate(cx-width/2,cy)
 g.fillStyle=dark;g.beginPath();g.roundRect(0,-height/2,width,height,height/2);g.fill()
 g.fillStyle='white';g.textBaseline='middle';g.fillText(text,22*s,.4*s)
 g.translate((text?11.8:10)*s,0);g.scale(s,s);g.beginPath()
 }
 if((type==='print'||type==='pads')&&p===1&&color==='#65f4cb'){
  g.moveTo(-5,0);g.lineTo(-1,4);g.lineTo(5,-4)
 }else if(type==='lock'){
  g.roundRect(-5,-1,10,8,1.5);g.moveTo(-3.5,-1);g.lineTo(-3.5,-4)
  g.arc(0,-4,3.5,pi,2*pi);g.lineTo(3.5,-4+3*p)
 }else if(type==='slip'){
  g.moveTo(0,-6);g.lineTo(0,6);g.moveTo(-5,1);g.lineTo(0,6);g.lineTo(5,1)
 }else if(type==='print'){
  for(const z of [-4,0,4]){g.moveTo(-5,z);g.lineTo(5,z)}
 }else{
  for(const j of [-1,1]){g.moveTo(3*j,-5);g.lineTo(6*j,-5);g.lineTo(6*j,5);g.lineTo(3*j,5)}
 }
 line(color,1.8);g.restore()
}

window.placeTags=()=>{
 let w=C.clientWidth,h=C.clientHeight,px=w/(cam.right-cam.left),used=[]
 drawLocal(w,h,px)
 function project(p){let q=p.clone().project(cam);return [(q.x+1)*w/2,(1-q.y)*h/2]}
 function avoid(p,rx,ry=rx){let [x,y]=project(p);used.push([x,y,rx*px+3,ry*px+3])}
 centers.forEach((c,i)=>avoid(c,i===3?.49:i===0?.5:.36,i===3?.33:i===0?.48:.36))
 avoid(seat,.44,.36)
 avoid(head.getWorldPosition(vec()),1.21,.93)
 avoid(swap.localToWorld(vec(0,.24,0)),.35,.42)
 if(ghost.visible)avoid(ghost.position,.36)
 const front=vec(0,0,1).applyQuaternion(cam.quaternion)
 if(fallMark.visible){
 const offset=vec(.455,0,0).applyQuaternion(cam.quaternion)
 fallMark.position.copy(work).add(offset).addScaledVector(front,.12)
 tipMark.position.copy(fallMark.position)
 tipMark.quaternion.copy(cam.quaternion)
 tipMark.rotateZ(pi)
 fallMark.quaternion.copy(cam.quaternion)
 }
 // Project the two axes from the actual jaw midpoint and sphere, even while paused.
 if(gauge.visible){
  const anchor=centerEstimate.clone().addScaledVector(front,.37)
  for(const o of [gauge,bracket,ringCenter,cursor,pointer])o.quaternion.copy(cam.quaternion)
  for(const o of [gauge,bracket,ringCenter])o.position.copy(anchor)
  const delta=vec(swap.position.x-centerEstimate.x,0,swap.position.z-centerEstimate.z)
  const right=vec(1,0,0).applyQuaternion(cam.quaternion),up=vec(0,1,0).applyQuaternion(cam.quaternion)
  cursor.position.copy(anchor).addScaledVector(right,delta.dot(right)).addScaledVector(up,.47)
  pointer.position.copy(cursor.position).addScaledVector(up,-.14)
 }
 for(let [j,o] of cuts.entries()){
 o.quaternion.copy(cam.quaternion);o.position.copy(centers[j+1]).addScaledVector(front,.353)
 }
 for(let el of allTags)if(!el.hidden)el.hidden=true
 for(let l of leaders)if(l.style.display!=='none')l.style.display='none'
 for(let {o,p,txt,kind} of tags){
 let center=o===seatTag?seat:drawings.find(d=>d.tag===o).c
 let [x,y]=project(center)
 if(x<0||x>w||y<0||y>h)continue
 if(o.textContent!==txt)o.textContent=txt
 if(o.className!=='tag '+kind)o.className='tag '+kind
 const token=kind+'|'+txt
 if(!labelSize.has(token)){
  o.hidden=false;labelSize.set(token,[o.offsetWidth/2,o.offsetHeight/2]);o.hidden=true
 }
 const [rw,rh]=labelSize.get(token)
 let radius=(center===seat?.45:center===centers[0]?.51:.385)*px
 let mass=txt.endsWith(' g')||txt.startsWith('Target ·')
 let dock=mass?project(vec(center.x,center===seat?.72:.957,center.z+.662)):[0,0]
 const below=[[0,-1],[-.62,-1],[.62,-1],[0,-2]]
 for(let [dx,dy] of [...(mass?below:[]),[0,0],[-.65,0],[.65,0],[-1.18,0],[1.18,0],[0,1],[-.8,1],[.8,1],[0,2]]){
 let X=(dy<0?dock[0]:x)+dx*(rw+12),Y=dy<0?dock[1]+rh+12+(-dy-1)*23:y-radius-14-rh-dy*23
 if(Y>h-rh-6||X<rw+3||X>w-rw-3||Y<rh+5||used.some(([u,v,a,b])=>Math.abs(u-X)<a+rw+3&&Math.abs(v-Y)<b+rh+3))continue
 used.push([X,Y,rw+3,rh+2]);o.hidden=false;o.style.left=X+'px';o.style.top=Y+'px'
 let l=leaders[allTags.indexOf(o)]
 l.style.display='';for(let [n,z] of Object.entries({x1:X,y1:dy<0?Y-rh+1:Y+rh-1,x2:dy<0?dock[0]:x,y2:dy<0?dock[1]+4:y-radius+1}))l.setAttribute(n,z)
 break
 }
 }
}
function limit(){
 if(!inputs.Language)return [1,'Language']
 if(!inputs.Depth&&!inputs.RGB)return [scan,'RGB or Depth']
 if(!inputs.Depth)return [match,'Depth']
 if(!inputs.Scale)return [weigh+.84,'Scale']
 if(!inputs.Touch)return [check,'Touch']
 if(!stored&&!freshStudy)return [evolve-.02,"Memory"]
 
 if(third){
 if(!physical)return [test3(probeAt),'Physical']
 return [end,'']
 }
 if(!physical)return [probeAt,'Physical']
 if(!slick||!simOn)return [contrastAt+2.1,'']
 return [end,'']
}
// Render the measured V1 trajectory as a translucent, non-physical replay.
const trace=group(fx),tape=group(trace),replayMat=new T.MeshBasicMaterial({color:0x8069df,transparent:true,opacity:.32,depthWrite:false})
for(let f of [-1,1]){
 let finger=new T.Mesh(new T.BoxGeometry(.11,.63,.21),replayMat)
 finger.position.set(f*.405,-.45,0);tape.add(finger)
}
let bridge=new T.Mesh(new T.BoxGeometry(.92,.16,.22),replayMat);bridge.position.y=-.14;tape.add(bridge)
const echo=net(work,0x664fca)
// Fit a sphere to a fresh depth pass without the display offset used for the point cloud.
function estimateCenter(){
 const origin=vec(-1.52,3.32,2.56),rows=Array.from({length:4},()=>[0,0,0,0,0])
 for(let x=-16;x<=16;x++)for(let y=-16;y<=16;y++){
 const d=vec(-2.56+x*.028,1.45+y*.032,3.76).sub(origin).normalize()
 raycaster.set(origin,d)
 let hit=raycaster.intersectObjects(objects,false)[0]
 if(hit?.object!==ball)continue
 let p=hit.point,f=[2*p.x,2*p.y,2*p.z,1,p.lengthSq()]
 rows.forEach((r,i)=>f.forEach((v,j)=>r[j]+=f[i]*v))
 }
 for(let i=0;i<4;i++){
 const row=rows[i],d=row[i]
 for(let j=0;j<5;j++)row[j]/=d
 for(let r of rows)if(r!==row){let m=r[i];for(let j=0;j<5;j++)r[j]-=row[j]*m}
 }
 return vec(...rows.slice(0,3).map(r=>Math.round(r[4]*1000)/1000))
}
const centerEstimate=estimateCenter()
const scanRings=[0,1,2].map(i=>{
 let o=circle(centerEstimate,.36,sky,.012,true)
 o.rotation.y=i*pi/3;return o
})
const lineAt=(x,y,z,xx,yy,zz,col)=>line([vec(x,y,z),vec(xx,yy,zz)],col,.012)
const gauge=lineAt(0,-.335,0,0,.335,0,0x159888)
const cursor=lineAt(0,-.14,0,0,.14,0,0x624dba)
const pointer=circle(work,.051,0x6d58ca,.018,true)
const bracket=lineAt(-.355,0,0,.355,0,0,0x159888)
const ringCenter=circle(work,.062,0x117c72,.013,true)
const baseGuide=circle(vec(work.x,1.105,work.z),.536,mint,.018)
// Short, reversible narrative cues share the original event clock.
const taskRings=centers.map((p,i)=>circle(vec(p.x,1.103,p.z),i===3?.58:.525,sky,.012))
const handoffTrail=Array.from({length:12},(_,i)=>{
 const o=new T.Mesh(new T.SphereGeometry(.024,10,6),new T.MeshBasicMaterial({color:0x8471db,transparent:true,depthWrite:false}))
 o.position.copy(route.getPointAt((i+1)*.019));fx.add(o);return o
})
const fallMark=line([vec(0,.015,0),vec(0,.16,0),vec(0,.32,0)],0xcd571f,.021)
fallMark.position.copy(work).add(vec(.455,.095,0))
const tipMark=new T.Mesh(new T.ConeGeometry(.05,.083,12),new T.MeshBasicMaterial({color:0xe87d37,transparent:true}))
tipMark.rotation.z=pi;tipMark.position.copy(fallMark.position);fx.add(tipMark)
function storyMarks(x){
 const locate=inputs.Language?smooth(x,4,5.1)*(1-smooth(x,scan-.92,scan)):0
 taskRings.forEach((o,i)=>fade(o,.89*locate*smooth(x,4+i*.26,4.72+i*.26)))
 const replay=smooth(x,withdraw+.15,withdraw+.82)*(1-smooth(x,learn-.55,learn))
 handoffTrail.forEach((o,i)=>fade(o,.9*replay*smooth(x,withdraw+.36+i*.06,withdraw+.78+i*.06)))
 fade(fallMark,.94*replay);fade(tipMark,.94*replay)
 fallMark.scale.y=Math.max(.001,detachHeight/.32)
}
const cues=[
 [learn,'Hypothesis 01','Was the grip off-center?','Initial grasp','Slip'],
 [recall,'Failure replay','The sphere slid down between the pads.','Recorded motion','V1 · 0.25 N setpoint'],
 [measure,'Test 01　/　Position','Locate the center again using depth.','Measure','Sphere center'],
 [align,'Test 01　/　Position','Align the midpoint of the pads with the sphere.','Recheck alignment','Same force · 0.25 N per pad'],
 [centered,'Test 01　/　Position','Centered. Repeat the lift at 0.25 N.','Centered ✓','0.25 N per pad'],
 [retry,'Test 01　/　Position','Centered. Repeat the lift at 0.25 N.','Centered ✓','0.25 N per pad'],
 [lift+delay,'Test 01　/　Position','Centered. Repeat the lift at 0.25 N.','Centered ✓','0.25 N per pad'],
 [slip+delay,'Test 01　/　Result','The centered grip slips, too.','Slip','Slow motion · 1/6 speed'],
 [settled+delay,'Test 01　/　Result','The sphere is back on the scale.','Initial · Slip','Centered · Slip'],
 [compare,'Evidence','Recentering alone did not prevent slipping.','Initial · Slip','Centered · Slip'],
 [consider,'Hypothesis 02','Would a stronger grip prevent slipping?','Next test','Change grip force']
]
function learnFrame(t){
 const rt=trialTime(t),r=t-recall,when=lift+Math.max(0,r)*.89
 const alpha=smooth(r,0,.24)*(1-smooth(r,2.11,2.62))
 trace.visible=alpha>0
 replayMat.opacity=alpha*.35
 let rise=riseAt(when<slip?when-lift:cut+(when-slip)/slow)
 tape.position.copy(work);tape.position.y+=.60+rise
 echo.position.copy(work);echo.position.y+=ballHeight(when,[0,gripY+rise])
 fade(echo,.82*alpha)
 const scanLevel=smooth(t,measure,measure+.4)*(1-smooth(t,align,align+.6))
 scanRings.forEach((o,i)=>fade(o,scanLevel*(.68+.3*Math.cos(3*t-i))))
 const amount=smooth(t,measure+1.3,align)*(1-smooth(t,centered+.33,centered+.98))
 
 
 
 fade(gauge,.92*amount);fade(bracket,.82*amount);fade(ringCenter,amount)
 const tracking=smooth(t,correct-.42,correct)*amount
 cursor.material.color.setHex(t>=centered?0x158971:0x6043ca)
 pointer.material.color.copy(cursor.material.color)
 fade(cursor,tracking);fade(pointer,tracking)
 fade(baseGuide,amount)
 if(t<learn||t>=forceStart)return
 const [key,heading,phrase,one,two]=cues.filter(row=>t>=row[0]).at(-1)
 let result=rt>=settled&&t>=retry&&t<consider
 const readout=result?'<span class="record">00　Initial　·　Slip</span><span class="record">01　Centered　·　Slip</span>':'<span>'+one+'</span><i>·</i><span>'+two+'</span>'
 const explain=observer&&t<recall?'Recheck alignment at the same force.':observer&&t>=recall&&t<measure?'Purple shows the earlier lift. The part stays on the scale.':observer&&t>=align&&t<retry?'The center is rechecked. Force stays at 0.25 N.':phrase
 describe(heading,explain,'learn'+key+result,readout)
}

const forceArt=[-1,1].map(side=>{
 const arrow=new T.ArrowHelper(vec(-side,0,0),work,.4,0x4466bc,.12,.09)
 fx.add(arrow)
 const field=new T.Sprite(new T.SpriteMaterial({...halo('#ffffff',.8),depthWrite:false,transparent:true}))
 fx.add(field)
 return {side,arrow,field}
})
function tactileMap(){
 const q=cv(124,94)
 q.canvas.className='pressureMap'
 return q
}
const fields=[tactileMap(),tactileMap()]
function drawField(q,P){
 const strength=Math.min(P/50,1)
 q.fillStyle='#243957';q.fillRect(0,0,124,94)
 for(let i=-5;i<=5;i++)for(let j=-3;j<=3;j++){
 let z=strength*Math.exp(-.14*i*i-.18*j*j)
 q.fillStyle=z>.7?'#ff9060':z>.46?'#ffd089':z>.2?'#83dfcf':z>.06?'#6da4dd':'#435777'
 q.beginPath();q.arc(62+i*10,47+j*11,3.6,0,7);q.fill()
 }
}
const legend=$('cross').innerHTML
function forceFrame(t){
 if(t>=review){for(const v of forceArt)v.arrow.visible=v.field.visible=false;return}
 const {f,pressure,capacity,weight}=loadAt(t)
 const showPressure=inputs.Touch||observer,warning=pressure>35
 const on=t>=touch&&t<open
 const color=showPressure&&warning?0xde7248:0x4469b7
 for(let {side,arrow,field} of forceArt){
  arrow.visible=on&&f>.01;field.visible=on&&showPressure&&pressure>1
  if(!on)continue
  let size=.18+f*.59
  arrow.position.copy(ball.position);arrow.position.x+=side*(.54+size)
  arrow.setColor(color);arrow.setLength(size,.113,.092)
  field.position.copy(ball.position);field.position.x+=side*.365;field.position.z+=.122
  field.scale.setScalar(.16+f*.28);field.material.color.setHex(warning?0xff773d:0x60f8ec)
 }
 if(t<forceStart){if($('cross').dataset.mode){$('cross').innerHTML=legend;delete $('cross').dataset.mode}return}
 if(!$('cross').dataset.mode){
 $('cross').dataset.mode='model';$('cross').innerHTML='<small>Model · friction cap</small><b id="limitN"></b><small>Weight · 0.235 N</small>'
 }
 $('limitN').textContent=capacity.toFixed(3)+' N'
 
 let caption=t<touch?'Keep the pads centered. Change only the force.':
 t<ramp?'Start at 0.25 N per pad.':
 t<raise?'Increase force at the same position.':
 t<check?'Test the hold just above the scale.':
 t<lower?'The grip holds, but pressure is high.':
 t<supported?'The grip holds. Set the sphere down.':
 t<open?'The scale supports the sphere. Ease the grip.':
 t<inspect?'Open the pads and withdraw.':
 t<conclusion?'Check the contact pads. Damage is unverified.':
 'The grip held, but pressure exceeded the limit.'
 const heading=t<raise?'Test 02　/　Force':t<inspect?'Test 02　/　Feedback':'Evidence'
 if(!on){
 const content=t<touch?'<span>Centered ✓</span><i>·</i><span>0.25 → 0.50 N per pad</span>':t<inspect?'<span>Supported ✓</span><i>·</i><span>0 N per pad</span>':'<span class="record">01　0.25 N · Slip</span><span class="record">02　0.50 N · High pressure</span>'
 describe(heading,caption,'force'+caption,content)
 return
 }
 if(t>=touch&&t<raise&&!warning)caption='Increase force from 0.25 to 0.50 N per pad.'
 if(warning&&t<lower)caption='High pressure. Keep the test lift low.'
 if(t>=lower&&t<open)caption='Set the sphere down before releasing the grip.'
 if(observer&&t>=touch&&t<raise&&!warning)caption='Compare the friction limit with the sphere’s weight.'
 if(!inputs.Touch&&!observer)caption=t>=check?'The grip holds. Is the pressure safe?':'The pressure sensor is off.'
 const id='tactile'+showPressure+observer
 describe(heading,caption,id,'<div id="gauge"><div class="measure"><small>Force / pad</small><b id="newtons"></b></div>'+(showPressure?'<div id="maps"></div><div class="measure pressure"><small id="source"></small><b id="kpa"></b><div id="track"><div id="level"></div></div></div><div class="measure"><small>Warning</small><b id="risk"></b></div>':'<span>Pressure unavailable</span>')+'</div>')
 $('newtons').textContent=f.toFixed(2)+' N'
 if(showPressure){
  if(!$('maps').children.length)fields.forEach((q,i)=>{q.canvas.title=(i?'Right':'Left')+' pad · schematic';$('maps').appendChild(q.canvas)})
  fields.forEach(q=>drawField(q,pressure))
  $('source').textContent=observer?'Model · mean':'Avg. pressure'
  $('kpa').textContent=pressure.toFixed(1)+' kPa'
  $('level').style.width=pressure/60*100+'%'
  $('level').style.background=warning?'#de784a':'#4caaa4'
  $('risk').textContent=warning?'> 35 kPa':'35 kPa'
  $('risk').style.color=warning?'#a74924':'#536380'
 }
}

const toggle=document.createElement('button');toggle.textContent='Memory';toggle.id='remember';toggle.setAttribute('aria-pressed','true')
const journal=$('journal'),memToggle=toggle,memo=$('memo')
let freshStudy=false;let stored=true,focusTrial=-1,historyKey='',priorBadge=''
const trials=[
 {at:settled,name:'Initial',force:.25,slip:true},
 {at:settled+delay,name:'Centered',force:.25,slip:true},
 {at:open,name:'Centered',force:.50,slip:false}
]
function recordsAt(time){
 const working=trials.filter(row=>time>=row.at).map((row,i)=>({...row,id:i,mass:24,tool:'V1',
 pressure:inputs.Touch?Math.round(100*row.force):null}))
 // A/B branches replay the same episode with and without retention.
 const saved=stored?working.map(row=>({...row})):[]
 const recalled=time>=retrieve?saved:working
 return {working,saved,recalled}
}
function sketch(row){
 const y=row.slip?32:23,c=row.slip?'#526ab3':'#b55c36'
 return '<svg viewBox="0 0 50 48" aria-hidden="true"><path d="M8 29V7H42V29 M19 3H31" fill="none" stroke="#435576" stroke-linecap="round" stroke-width="4"/><circle cx="25" cy="'+y+'" r="12" fill="#ffac50"/><circle cx="21" cy="'+(y-4)+'" r="3.4" fill="#ffdda6"/>'+(row.slip?'<path d="M25 21V36m-5-5 5 5 5-5" fill="none" stroke="white" stroke-width="2.3"/>':'<path d="M10 18v11m30-11v11" stroke="#ed7848" stroke-width="5"/><path d="M25 17v7m0 2v2" stroke="white" stroke-width="2.6"/>')+'</svg>'
}
function card(row,active){
 const id=row.id,pressure=row.pressure===null?'?':row.pressure+' kPa'
 return '<button class="trial '+(active?'lit ':'')+(row.slip?'slip':'risk')+'" data-id="'+id+'" aria-pressed="'+(focusTrial===id)+'">'+sketch(row)+'<div><small>0'+id+'　'+row.name+'</small><b>'+row.force.toFixed(2)+' N</b><em>'+pressure+'</em><div>'+(row.slip?'Slipped':'Held · High pressure')+'</div></div></button>'
}
function memoryFrame(t){
 const {working,saved,recalled}=recordsAt(t),past=t>=retrieve&&!freshStudy,records=past?recalled:working
 const recent=working.at(-1),count=records.length
 const reviewing=t>=review
 const badge=(past?'next':stored?'saved':'session')+count
 journal.hidden=t<settled
 if(priorBadge!==badge){
 priorBadge=badge
 journal.innerHTML='<b>'+(past?'Recall':stored?'Saved':'This run')+'</b>'+trials.map((_,i)=>'<i class="'+(i<count?'done':'')+'"></i>').join('')
 }
 if(t>=study){historyKey="";return}
 if(!reviewing){focusTrial=-1;historyKey='';return}
 const slips=records.filter(r=>r.slip)
 const unsafe=records.find(r=>!r.slip&&r.pressure>35)
 const segment=t<compareForce?0:t<update?1:t<retrieve?2:3
 const key=[segment,stored,focusTrial,inputs.Touch,observer].join('/')
 if(historyKey===key)return
 historyKey=key
 let title=['Compare 00 + 01　/　Position','Compare 01 + 02　/　Force','Strategy update','Next run　/　Recall check'][segment]
 let text=[
 'Both grasps slipped at 0.25 N per pad.',
 'At 0.50 N the grip held, but pressure reached 50 kPa.',
 'More force stopped slip but raised pressure.',
 recalled.length&&unsafe&&slips.length?'Could the flat pads explain both results?':'No saved trials. Start with a fresh test.'
 ][segment]
 const active=segment===0?[0,1]:segment===1?[1,2]:[0,1,2]
 let note=['Same force · Alignment rechecked','Same position · Warning above 35 kPa',stored?'3 trials saved · Internal damage unknown':'Current run only · No trials saved',count?'V1 · 24 g sphere · 3 trials recalled':'Memory off · Nothing to recall'][segment]
 if(segment===3&&freshStudy){title='Current run  /  V1';text='Use the fresh measurements to redesign the pads.';note='Current run only · No trials saved'}
 if(observer&&segment===2)text='A pressure warning cannot confirm internal damage.'
 const sel=records[focusTrial]
 if(sel){
 title='Trial 0'+sel.id+'　/　V1 · 24 g'
 text=['The first lift slipped. Check the alignment.','Centering alone did not prevent the slip.','The grip held. Pressure exceeded the warning level.'][sel.id]
 note='Force per pad · Mean pressure · Select again to return'
 }
 let cards=records.map(r=>card(r,sel?sel.id===r.id:active.includes(r.id))).join('')
 if(!count)cards='<div class="noRecall">No prior grip settings available</div>'
 describe(title,text,'memory'+key,'<section class="results"><div class="cards">'+cards+'</div><div class="explain">'+note+'</div></section>')
}
$('evidence').addEventListener('click',e=>{
 const card=e.target.closest('[data-id]');if(!card)return
 const id=+card.dataset.id;focusTrial=focusTrial===id?-1:id
 pause(true);show(t)
})
memToggle.onclick=()=>{
 freshStudy=false;const resumeCAD=blocked==="Memory";stored=!stored;focusTrial=-1;if(resumeCAD)pause(false)
 memToggle.setAttribute('aria-pressed',stored)
 show(t)
}
memo.onclick=()=>{jumpCamera();focusTrial=-1;pause(false);show(review-1.2)}

let chosenArea=null
// Schematic overlays track the sphere. Each profile follows the measured radius.
const outlines=[-1,1].map(side=>{
 const pts=Array.from({length:25},(_,i)=>i/12-1)
 const flat=line(pts.map(u=>vec(side*.389,u*.169,0)),0x6883e4,.021)
 const curved=line(pts.map(u=>vec(side*.389*Math.cos(u*.59),.389*Math.sin(u*.59),0)),0x4974df,.021)
 const dot=line(pts.map(u=>vec(side*.352*Math.cos(u*.14),.352*Math.sin(u*.14),0)),0xff6e34,.03)
 const arc=line(pts.map(u=>vec(side*.352*Math.cos(u*.39),.352*Math.sin(u*.39),0)),0x28d7bd,.029)
 return [flat,dot,curved,arc]
})
function studyFrame(time){
 const on=time>=study&&(stored||freshStudy)
 if(!on)chosenArea=null
 const mix=chosenArea===null?smooth(time,spread+.48,spread+1.96):+(chosenArea===25)
 const alpha=on?(chosenArea===null?smooth(time,study+.25,study+1.14):1):0
 for(const set of outlines)set.forEach((o,i)=>{
  o.position.copy(ball.position)
  fade(o,alpha*(1-smooth(time,evolve+.82,evolve+2.06))*(i<2?1-mix:mix))
 })
 if(time<study||time>=evolve)return
 focusTrial=-1
 if(!stored&&!freshStudy){
 const noData=time<spread?0:time<proposal?1:2
 describe('Next run  /  No recall',['No stored measurements for these pads.','A new lift must check both slip and pressure.','Enable Memory or repeat the V1 tests.'][noData],'emptyStudy'+noData,'<div class="results"><button id="retest">Replay V1 tests ↻</button><div class="explain">Memory off · No previous measurements</div></div>')
 return
 }
 const area=Math.round(10+15*mix),pressure=500/area
 const stage=chosenArea!==null?3:time<spread?0:time<proposal?1:2
 const robotText=['The force is concentrated on two small patches.','Would wider pads reduce pressure?','Try a curve that follows the sphere.','Compare mean pressure at the same force.']
 const observerText=['The V1 reading exceeded the 35 kPa warning level.','The estimate assumes a larger contact area.','Peak pressure and grip stability still need testing.','A lower mean does not rule out local damage.']
 const id='pad'+stage+observer+chosenArea
 if(info!==id){
 describe(['V1  /  Contact map','Hypothesis  /  Same force','V2  /  Proposed test','Contact area  /  Preview'][stage],(observer?observerText:robotText)[stage],id,
 '<div class="study"><div class="choices"><button data-area="10">V1 · Flat</button><div class="gauge"><b id="mean"></b><div class="track"><div id="barP"></div></div></div><button data-area="25">V2 · Curved</button></div><div class="details">0.50 N per pad　·　<span id="areaVal"></span>　·　35 kPa warning</div></div>')
 }
 $('areaVal').textContent=area.toFixed(0)+' mm²'
 $('mean').textContent=Math.round(pressure)+' kPa'+(mix?' est.':'')
 const fill=$('barP')
 fill.style.width=pressure/60*100+'%'
 fill.style.background=pressure>35?'#e48552':'#20ab9a'
 for(const b of $('evidence').querySelectorAll('[data-area]'))b.setAttribute('aria-pressed',+b.dataset.area===(mix>.5?25:10))
}
$('evidence').addEventListener('click',e=>{
 const b=e.target.closest('[data-area]')
 if(b){chosenArea=+b.dataset.area;pause(true);show(t)}
 if(e.target.id==='retest'){freshStudy=true;auto();pause(false);show(attempt)}
})

const displayCAD=S.children.find(o=>Math.abs(o.position.x+2.02)<.001&&Math.abs(o.position.y-3.21)<.001&&o.material?.isMeshBasicMaterial)
const originalCAD=displayCAD.material.map,board=cv(1200,766),draftMap=map(board)
let drawn=-1
function drawCAD(t){
 const q=board,cyan='#82e6ff',teal='#62f0cd',white='#e7f5ff',peach='#ffa769',steel='#88a9d9'
 const fit=smooth(t,profileAt,profileAt+2),bend=smooth(t,curveAt,curveAt+1.75),mirrorPad=smooth(t,curveAt+1.62,curveAt+3.23),lock=smooth(t,assembled,assembled+1.35)
 const phase=t<profileAt?0:t<curveAt?1:t<assembled?2:3
 const marking=t>=curveAt+1.65;const stamp=[fontRevision,third,phase,fit,bend,mirrorPad,lock,marking].join('/')
 if(stamp===drawn)return
 drawn=stamp
 function path(pts,c,w=3,fill=null){q.beginPath();pts.forEach(([x,y],i)=>i?q.lineTo(x,y):q.moveTo(x,y));if(fill){q.closePath();q.fillStyle=fill;q.fill()}q.lineWidth=w;q.strokeStyle=c;q.stroke()}
 function txt(x,y,s,c=white,size=32){q.fillStyle=c;q.font='600 '+size+'px '+labFont;q.fillText(s,x,y)}
 function circ(x,y,r,c,w=3){q.strokeStyle=c;q.lineWidth=w;q.beginPath();q.arc(x,y,r,0,2*pi);q.stroke()}
 function box(x,y,w,h,c,fill){path([[x,y],[x+w,y],[x+w,y+h],[x,y+h]],c,3,fill)}
 q.fillStyle='#142e49';q.fillRect(0,0,1200,766);q.save();q.translate(80,30);q.scale(.919,.919)
 for(let i=0;i<1200;i+=40)path([[i,0],[i,766]],'#23425f',1.5)
 for(let i=0;i<766;i+=40)path([[0,i],[1200,i]],'#23425f',1.5)
 txt(42,61,third?['01  /  V2 SLIP','02  /  KEEP R20','03  /  ADD TREAD','04  /  V3 DRAFT'][phase]:['01  /  V1 CONTACT','02  /  FIT RADIUS',marking?'03  /  MIRROR':'03  /  FORM PAD','04  /  V2 DRAFT'][phase],white,38)
 txt(902,58,'CAD  /  mm',cyan,30)
 path([[40,90],[1160,90]],steel,2);path([[820,118],[820,725]],steel,2)
 const cx=414,cy=466,r=153
 q.save();q.translate(cx,cy)
 q.setLineDash([12,10]);path([[-340,0],[340,0]],steel,2);path([[0,-362],[0,245]],steel,2);q.setLineDash([])
 const grad=q.createRadialGradient(-50,-72,4,0,0,160);grad.addColorStop(0,'#f8ad6566');grad.addColorStop(1,'#f6954222')
 q.fillStyle=grad;circ(0,0,r,peach,4);q.fill()
 q.strokeStyle='#ffcb9188';q.lineWidth=2
 for(const h of [42,91]){q.beginPath();q.ellipse(0,0,r,h,0,0,2*pi);q.stroke()}
 box(-72,-340,144,48,steel,'#405977');box(-277,-294,554,68,cyan,'#315678')
 for(const side of [-1,1]){
 q.save();q.scale(side,1)
 box(197,-222,55,322,steel,'#344e71');box(177,-273,97,73,cyan,'#3d6284');circ(226,-237,13,white,3)
 const rubber=side===1?bend:mirrorPad,form=third?1:rubber
 const arc=Array.from({length:49},(_,i)=>{const y=(i/24-1)*(64+36*form);return [r+(Math.sqrt(r*r-y*y)-r)*form,y]})
 const c=form>.01?teal:peach
 q.save()
 path([...arc,[197,arc.at(-1)[1]],[197,arc[0][1]]],c,4,form>.01?'#267e84':'#925e4b')
 path(arc.slice(6,43),third?'#82a5da':c,9)
 if(third){q.globalAlpha=rubber;path(arc,teal,15);for(let j=3;j<48;j+=4){let [x,y]=arc[j];path([[x-4,y],[x+14,y-4]],'#135255',5)}}q.restore()
 if(lock>0){q.save();q.globalAlpha=lock;circ(226,-237,23,teal,4);path([[214,-236],[222,-228],[237,-245]],teal,5);q.restore()}
 if(fit>0&&form<1){q.globalAlpha=fit*(1-form);q.setLineDash([9,7]);q.beginPath();q.arc(0,0,r+2,-.72,.72);q.strokeStyle=cyan;q.lineWidth=4;q.stroke()}
 q.restore()
 }
 q.globalAlpha=fit;path([[0,0],[106,-109]],white,3);circ(0,0,6,white);txt(-63,-64,'R20',white,30);q.globalAlpha=1
 path([[-r,165],[-r,213],[r,213],[r,165]],steel,2);box(-98,184,196,57,'#142e49','#142e49');txt(-80,224,'Ø 40 mm',white,35)
 q.restore()
 txt(872,160,'PAD DETAIL',steel,28)
 q.save();q.translate(961,342)
 const detail=Array.from({length:42},(_,i)=>{const y=(i/20.5-1)*109;return [54+(third?1:bend)*(Math.sqrt(154**2-y*y)-154),y]})
 path([...detail,[153,109],[153,-109]],cyan,4,'#33597b');path(detail,bend>.01?teal:peach,11)
 q.setLineDash([8,8]);q.beginPath();q.arc(-100,0,154,-.86,.86);q.strokeStyle=white;q.lineWidth=2;q.stroke();q.restore()
 if(third){
 q.save();q.globalAlpha=bend;q.translate(961,342);path(detail,teal,24)
 for(let j=2;j<41;j+=4){let [x,y]=detail[j];path([[x-8,y],[x+18,y-5]],'#164957',7)}q.restore()
 txt(857,552,phase<2?'V2  /  SLIP':'V3  /  TREAD',phase<2?peach:teal,31)
 txt(857,621,phase<2?'μ 0.30':'μ 0.65',white,43);txt(857,678,phase<2?'ESTIMATE':'TARGET',steel,29)
 }else{
 txt(864,552,phase<2?'FLAT PAD':'CURVED PAD',phase<2?peach:teal,32)
 txt(864,621,phase<2?'10 mm²':'25 mm²',white,46)
 txt(864,678,phase<2?'BASELINE':'TARGET',steel,29)
 }
 q.restore();draftMap.needsUpdate=true
}
// The wrist is still at the keyboard. Keep the opening readout inside
// the left 68% until the robot has rolled clear of the detail column.
const opening=cv(1200,766),openingMap=map(opening)
let openingKey=''
function showOpening(x){
 if(x<run||x>=run+4.75)return
 const alpha=1-smooth(x,run+3.6,run+4.75)
 displayCAD.material.map=openingMap
 const key=fontRevision+'-'+third+'-'+alpha
 if(key===openingKey)return
 openingKey=key
 opening.drawImage(board.canvas,0,0)
 opening.save()
 opening.globalAlpha=alpha
 opening.fillStyle='#142e49'
 opening.fillRect(0,0,1200,109)
 opening.fillRect(820,108,380,658)
 opening.fillStyle='#e7f5ff'
 opening.font='600 39px '+labFont
 opening.fillText(third?'V2 SLIP':'V1 CONTACT',92,84)
 opening.fillStyle='#ffbd88'
 opening.font='bold 48px '+labFont
 opening.fillText(third?'μ 0.30':'10 mm²',500,86)
 opening.restore()
 openingMap.needsUpdate=true
}

function designFrame(t){
 displayCAD.material.map=t>=run?draftMap:originalCAD
 if(t>=run){drawCAD(t);showOpening(t)}
 cad.material.emissive.set(t>=run?0x38dcc8:0)
 if(third||t<evolve||t>=simulate)return
 journal.hidden=true
 const phase=[depart,arrive,run+.85,profileAt,curveAt,curveAt+1.65,assembled,assembled+1.8].filter(x=>t>=x).length
 const titles=['Design goal','Move to CAD','Workstation','01   /   Inspect V1','02   /   Extract profile','03   /   Shape one pad','03   /   Mirror the pad','04   /   Check mounting','V2   /   Draft ready']
 const lines=['How can I grip safely without squeezing harder?','Take the contact map to the CAD workstation.','Load the sphere profile and V1 pressure data.','Check the two narrow contacts on V1.','Use the sphere’s 20 mm radius as a guide.','Trace the sphere’s curve.','Mirror the curve onto the left pad.','Check both mounts.','V2 is ready for simulation.']
 const details=['V1 · Flat　→　V2 · Curved','V1 · 50 kPa　/　Warning 35 kPa','Ø 40 mm · 10 mm² per pad','10 mm² per pad · 50 kPa','Ø 40 mm → R 20 mm','R 20 mm · Right pad','Target · 25 mm² per pad','Same body · New pads','V2 · Unverified']
 const notes=['V2 keeps the drive and changes the pad profile.','The measured pressure exceeded 35 kPa.','The physical gripper is still V1.','0.50 N on 10 mm² gave a mean of 50 kPa.','The sphere is 40 mm across. Its radius is 20 mm.','The dashed arc guides the new inner face.','The left and right pads share one profile.','The original mounting points stay fixed.','Contact area is a target. Stability is unknown.']
 describe(titles[phase],observer?notes[phase]:lines[phase],'design'+phase+observer,'<span>'+details[phase]+'</span>'+(phase>=3?'<button id="blueprint">View CAD</button>':''))
}

let simOn=true, resumeSim=true
const simScreen=cv(1200,766),screenTex=map(simScreen)
let lastBlend=-1,lastBlendVersion=null
function projectScreen(u){
 if(!u){lastBlend=-1;return}
 displayCAD.material.map=screenTex
 if(lastBlend===u&&lastBlendVersion===third)return
 lastBlendVersion=third
 lastBlend=u
 const q=simScreen
 q.drawImage(board.canvas,0,0);q.globalAlpha=u
 q.fillStyle='#172e4b';q.fillRect(0,0,1200,766)
 q.strokeStyle='#274664';q.lineWidth=1.3
 for(let i=0;i<1200;i+=48){q.strokeRect(i,0,48,766);q.strokeRect(0,i,1200,48)}
 q.font='bold 30px '+labFont;q.fillStyle='#90cfe6';q.fillText(third?'V3  /  SLICK':'V2  /  DRY',76,78)
 q.globalAlpha=1;screenTex.needsUpdate=true
}
const simButton=document.createElement('button')
simButton.id='simButton';simButton.textContent='Simulation';simButton.setAttribute('aria-pressed','true')
const twin=group(S),carriage=group(twin),sample=group(carriage),fixture=group(twin)
const violet=0x727ff0,ice=0xa2efff,sea=0x46f6ce,inkCAD=0x374987
const shellRadius=.48
function holo(parent,geo,color,opacity=1){
 const mat=new T.MeshBasicMaterial({color,transparent:true,opacity,side:T.DoubleSide})
 const o=new T.Mesh(geo,mat);o.userData.strength=opacity;parent.add(o);return o
}
function frame(parent,w,h,d,x,y,z,c=inkCAD){
 const o=holo(parent,new T.BoxGeometry(w,h,d),c,.91);o.position.set(x,y,z)
 const edges=new T.LineSegments(new T.EdgesGeometry(o.geometry),new T.LineBasicMaterial({color:ice,transparent:true}))
 o.add(edges);return o
}
function hoop(parent,r,y,color,th=.009){
 const m=holo(parent,new T.TorusGeometry(r,th,8,96),color,.9)
 m.rotation.x=H;m.position.y=y;return m
}
const orb=holo(sample,new T.SphereGeometry(shellRadius,64,40),0xf59c43,.94)
orb.renderOrder=1;orb.material=new T.MeshPhongMaterial({color:0xffac50,emissive:0x67320a,transparent:true,shininess:58,depthWrite:false})
// UV lines on the virtual workpiece add no collision geometry.
const sphereGrid=cv(1024,512)
sphereGrid.fillStyle='#ffb04c';sphereGrid.fillRect(0,0,1024,512)
sphereGrid.strokeStyle='#ffe3a4';sphereGrid.lineWidth=2.4
for(let i=0;i<16;i++)sphereGrid.strokeRect(i*64,0,64,512)
for(let i=1;i<8;i++){sphereGrid.beginPath();sphereGrid.moveTo(0,i*64);sphereGrid.lineTo(1024,i*64);sphereGrid.stroke()}
orb.material.color.setHex(0xffffff);orb.material.map=map(sphereGrid)
orb.material.emissive.setHex(0x512006)
const plate=holo(fixture,new T.CylinderGeometry(.88,.91,.055,80),0x344987,.74)
plate.position.y=-shellRadius-.055/2
for(const r of [.36,.6,.87])hoop(fixture,r,-.477,ice,.006)
const rim=hoop(fixture,.9,-.503,ice,.016)
// Two guides support the moving crosshead behind the gripper.
for(const side of [-1,1]){
 const post=frame(fixture,.058,2.31,.066,side*.38,.674,-.676)
 post.userData.strength=.63
 frame(carriage,.108,.167,.13,side*.38,1.03,-.676,violet)
}
frame(fixture,.91,.078,.14,0,1.863,-.676)
frame(carriage,.84,.132,.14,0,1.03,-.55)
frame(carriage,.33,.132,.31,0,1.03,-.325)
frame(carriage,2.24,.19,.39,0,.86,0)
frame(carriage,.53,.15,.34,0,1.03,0,violet)
frame(carriage,2.06,.045,.018,0,.86,.201,violet)
const jawsV2=[],patches=[],simTread=[]
for(const side of [-1,1]){
 const jaw=group(carriage);jawsV2.push({jaw,side})
 frame(jaw,.156,1.11,.29,side*.728,.28,0)
 frame(jaw,.305,.245,.43,side*.728,.863,0,violet)
 const bolt=holo(jaw,new T.CylinderGeometry(.067,.067,.035,32),ice);bolt.rotation.x=H;bolt.position.set(side*.728,.862,.224)
 // Radius 20 mm, assumed effective spherical contact area 25 mm².
 const n=64,xyz=[],faces=[],R=shellRadius,sag=25*(R/20)**2/(2*pi*R)
 for(let i=0;i<=n;i++)for(let j=0;j<=n;j++){
  const y=.305*(i*2/n-1),z=.155*(j*2/n-1)
  const x=Math.sqrt(R*R-y*y-z*z),clearance=Math.min(R-x,.00009)+Math.max(0,R-x-sag)*.30
  xyz.push(x+clearance,y,z,.65,y,z)
  const a=2*(i*(n+1)+j),b=a+2,c=a+2*(n+1),d=c+2
  if(i<n&&j<n)faces.push(a,b,c,c,b,d,a+1,c+1,b+1,b+1,c+1,d+1)
  if((i===0||i===n)&&j<n)faces.push(a,a+1,b,b,a+1,b+1)
  if((j===0||j===n)&&i<n)faces.push(a,c,a+1,a+1,c,c+1)
 }
 const geo=new T.BufferGeometry()
 geo.setAttribute('position',new T.Float32BufferAttribute(xyz,3));geo.setIndex(faces);geo.computeVertexNormals()
 const pad=holo(jaw,geo,0x6578da,.93);pad.scale.x=side
 const edge=new T.LineSegments(new T.EdgesGeometry(pad.geometry,9),new T.LineBasicMaterial({color:ice,transparent:true}));pad.add(edge)
 const arc=new T.CatmullRomCurve3(Array.from({length:33},(_,i)=>{const y=(i/16-1)*.30;const x=Math.sqrt(.48**2-y*y-.155**2);return vec(side*(x+.30*(.48-x-sag)),y,.156)}))
 const strip=holo(jaw,new T.TubeGeometry(arc,36,.012,8,false),ice);patches.push(strip)
 for(let j=-4;j<=4;j++){
 const y=.064*j,xx=Math.sqrt(.48**2-y*y-.155**2)
 const rib=holo(jaw,new T.BoxGeometry(.092,.027,.008),0x46f6ce,.96)
 rib.position.set(side*(xx+.30*(.48-xx-sag)+.035),y,.162);rib.rotation.z=side*.12;simTread.push(rib)
 }
}
const arrows=[]
function vector(x,y,z,dx,dy,length,color){
 const o=new T.ArrowHelper(vec(dx,dy,0),vec(x,y,z),length,color,.11,.092)
 o.line.material.transparent=o.cone.material.transparent=true
 o.line.visible=false
 const stem=holo(o,new T.CylinderGeometry(.010,.010,1,10),color)
 o.userData.stem=stem
 carriage.add(o);arrows.push(o);return o
}
for(const side of [-1,1])vector(side*1.255,0,.26,-side,0,.42,ice)
for(const side of [-1,1])vector(.51*side,-.08,.18,0,1,.262,sea)
const gravity=vector(0,0,0,0,-1,.42,0x19314f)
gravity.traverse(o=>{if(o.material){o.material.depthTest=false;o.material.depthWrite=false;o.renderOrder=8}})
const massDot=holo(carriage,new T.SphereGeometry(.024,16,12),0x19314f)
massDot.material.depthTest=false;massDot.material.depthWrite=false;massDot.renderOrder=9
const simMaterials=[]
twin.traverse(o=>{if(o.material)simMaterials.push([o.material,o.userData.strength??1])})
function modelAt(t){
 const u=smooth(t,simulate,clampAt),grip=smooth(t,clampAt+.2,preloadAt-.2),f=.25*smooth(t,preloadAt,preloadAt+1.55)
 const mu=third?.65:.60,weight=.024*9.81,cap=2*mu*f,pressure=f*1000/25
 const duration=heldAt-testLift,travel=.595*(.020/shellRadius)
 const phase=T.MathUtils.clamp((t-testLift)/duration,0,1)
 const acceleration=60*phase*(1-phase)*(1-2*phase)*travel/(duration**2)
 const demand=.024*(9.81+acceleration)
 const pass=cap>=weight+.024*10/Math.sqrt(3)*travel/(duration**2)
 return {u,grip,f,demand,travel,cap,weight,pressure,pass,lift:pass ? .595*Math.min(1,smooth(t,testLift,heldAt)) : 0}
}
function simulateFrame(t){
 const on=t>=simulate&&t<toPrinter&&simOn
 twin.visible=on;for(const o of simTread)o.visible=third
 const u=on?smooth(t,simulate,clampAt):0
 if(t>=simulate)journal.hidden=true
 projectScreen(smooth(u,0,.73)*(1-smooth(t,fab,fab+1.36)))
 if(!on){
 if(false)describe('Simulation off','Enable Simulation to test the V2 draft.','simoff','<span>Dry surface · Untested</span><button id="blueprint">View CAD</button>')
 return
 }
 const m=modelAt(t),alpha=smooth(t,simulate+.13,simulate+1.55)*(1-smooth(t,fab,fab+1.36))
 twin.position.set(-2.49-.38*u,2.934-.175*u,-4.225+1.20*u)
 twin.scale.setScalar(.05+.95*u)
 twin.rotation.y=-.455*u
 for(const [mat,opacity] of simMaterials)mat.opacity=alpha*opacity
 carriage.position.y=m.lift
 for(const {jaw,side} of jawsV2)jaw.position.x=side*.216*(1-m.grip)
 for(const strip of patches)strip.material.color.setHex(third?0x37edb0:m.grip<.999?ice:sea)
 rim.material.color.setHex(t>=heldAt+1.55?sea:ice)
 const axial=smooth(t,preloadAt,preloadAt+.45)*(1-smooth(t,balanceAt-.4,balanceAt))
 const loads=smooth(t,testLift,testLift+.30)*(1-smooth(t,heldAt+.4,heldAt+1.45))
 massDot.visible=loads>.001;massDot.material.opacity=loads
 arrows.forEach((o,i)=>{
  const a=i<2?axial:loads
  if(i<2){
   const len=.42*m.f/.25;o.position.x=(i===0?-1:1)*(.835+len)
   o.setLength(Math.max(.001,len),Math.min(.11,len*.5),Math.min(.092,len*.4))
  }else if(i<4)o.setLength(.21*m.demand/m.weight,.09,.084)
  const stem=o.userData.stem
  stem.scale.y=o.line.scale.y;stem.position.y=stem.scale.y/2
  o.visible=a>.01;stem.material.opacity=o.cone.material.opacity=a
 })
 if(t>=fab)return
 const idx=[clampAt,preloadAt,balanceAt,testLift,heldAt,heldAt+1.55].filter(at=>t>=at).length
 const names=['Digital twin','Align & close','Pad force','Lift check','Virtual lift','Hold test','Dry test passed']
 const robot=['Test V2 on a dry virtual sphere.','Close the curved pads around the sphere.','Apply 0.25 N on each side.','The dry grip can support the sphere.','Lift slowly and watch for slip.','Hold still. Check the contact points.','V2 holds on the simulated dry surface.']
 const notes=['The physical gripper remains V1.','The reference sphere is 40 mm across.','Mean pressure uses a target area of 25 mm² per pad.','Friction limit = 2 × 0.60 × 0.25 N.','Each contact supports half the lifting load.','Check for motion relative to the pads.','Only the dry case passed. No physical test yet.']
 const key='sim'+third+idx+observer
 if(info!==key){
 let content=[
 'V2 · 24 g sphere　 /　 Dry · μ 0.60',
 'Ø 40 mm　 /　 Pad radius 20 mm',
 '<b id="simLoad"></b><i>·</i><b id="simMean"></b>',
 '<div class="compareLoads"><div>Friction limit<em><u style="width:100%"></u></em>'+m.cap.toFixed(3)+' N</div><div>Weight<em><u style="width:'+100*m.weight/m.cap+'%"></u></em>'+m.weight.toFixed(3)+' N</div></div>',
 observer?'<b class="up">↑ '+(m.weight/2).toFixed(3)+' N / side</b><i>≈</i><b>½ weight</b>':'<b class="up">↑ Friction on each side</b><i>·</i><b>↓ Weight</b>',
 'Lift '+(m.travel*1000).toFixed(1)+' mm　 /　 Dry · μ 0.60',
 '<b class="up">✓ Dry · Held</b><button id="rerun">Replay test</button><button id="blueprint">View CAD</button>'
 ][idx]
 if(third){
 names[6]='Slick test passed'
 if(idx===3){
 const compare=(label,value,color)=>'<div>'+label+'<em><u style="background:'+color+';width:'+100*value/m.cap+'%"></u></em>'+value.toFixed(3)+' N</div>'
 content='<div class="compareLoads gripLimits">'+compare('V2 limit',capacityAt(.30),'#ce7749')+compare('Weight',m.weight,'#5b72a8')+compare('V3 target',m.cap,'#228e84')+'</div>'
 }
 robot[0]='Test the new tread on the slick sphere.';robot[3]='V3 can hold 24 g if the lining reaches its target.';robot[6]='V3 holds in simulation. Test the hardware next.'
 notes[0]='Use the same mass and pad force.';notes[3]='Same force per pad. Target μ rises to 0.65.';notes[6]='The target friction is still an assumption.'
 }
 if(idx!==6)content+='<button id="blueprint">View CAD</button>'
 describe((third?'V3':'V2')+'  /  '+names[idx],observer?notes[idx]:robot[idx],key,'<div class="simData">'+(third&&idx!==3?content.replace('V2','V3').replace('Dry','Slick').replace('μ 0.60','target μ 0.65'):content)+'</div>')
 }
 if(idx===4&&observer)$('evidence').querySelector('.up').textContent='↑ '+(m.demand/2).toFixed(3)+' N / side'
 if(idx===2){$('simLoad').textContent=m.f.toFixed(2)+' N per pad';$('simMean').textContent=m.pressure.toFixed(1)+' kPa mean'}
}
simButton.onclick=()=>{
 simOn=!simOn;simButton.setAttribute('aria-pressed',simOn)
 if(third){
 if(simOn&&t>=at3(fab)&&t<at3(toPrinter))show(at3(simulate))
 else show(t)
 return
 }
 if(t>=contrastAt&&simOn&&slick){pause(paused&&!['Replay','Retry'].includes(play.textContent));show(contrastAt);return}
 if(t>=simulate&&t<fab+.05){
 if(!simOn)resumeSim=!paused
 pause(!resumeSim);show(simOn?simulate:fab)
 }else{resumeSim=true;show(t)}
}
$('evidence').addEventListener('click',e=>{if(e.target.id==='rerun'){auto();pause(false);show(third?at3(simulate):simulate)}})

function fabFrame(t){
 if(third||t<fab||t>=returnAt)return
 journal.hidden=true
 const i=[toPrinter,controlsAt,start+.46,buildAt,built,ship,across,fitAt,latched,leave,rackAt,releaseAt-.31,drop+.38,lockAt-.24,take+.22,cycle,cycle+1.76].filter(at=>t>=at).length
 const label=['Fabrication','Printer','Start job','Prepare bed','Print fingers','Clear nozzle','Transport','Transfer','Fit fingers','Latch','Tool station','Return V1','Release V1','Align V2','Lock V2','Lift V2','Travel check','V2 installed'][i]
 const robotLine=[simOn?'Send the dry-tested design to the printer.':'Send the untested V2 design to the printer.','Move to the printer with V1 attached.','Start the paired finger print.','Raise the build plate to the nozzle.','Build the two curved fingers together.','Park the nozzle and align the tray.','Send the pair to the tool rack.','Slide the tray under the V2 drive.','Raise both fingers into the sockets.','Latch the fingers and lower the tray.','Move to the exchange rack.','Seat V1 on its supports.','Unlock the wrist while the rack supports V1.','Align the wrist with V2.','Lock the new tool before lifting.','Lift clear of the rack.','Close and reopen the curved fingers.','V2 is installed. Grip stability is untested.'][i]
 const data=['CAD → Print queue','V1 · Attached','V2 · Two fingers','Build plate · Z axis','Time-lapse','Print complete','Transfer rails','V2 · Drive ready','Tray lift','V2 · Assembled','V1 · Approaching rack','V1 · Rack A','V1 · Supported','V2 · Rack B','Wrist coupling','V2 · Attached','No load','Physical test pending'][i]
 const notes=['Only the fingers need printing.','The wrist still carries V1.','The right hand operates the printer.','The bed moves down as the layers build.','Each pass adds a thin section to both parts.','The nozzle parks before the tray moves.','The shuttle carries both parts on one tray.','The drive and wrist socket are prebuilt.','The lift aligns both inserts with the drive.','The rack now supports the assembled tool.','The aisle is clear. V1 stays on the wrist.','The rack takes the load before release.','The wrist separates after unlocking.','The wrist axis lines up with the socket.','The locking ring turns before the tool moves.','The wrist carries V2. V1 stays parked.','Only the jaw travel is being checked.','The hardware is ready. Grip stability is unknown.'][i]
 const layer=Math.min(countLayers,1+Math.floor(countLayers*(t-buildAt)/(built-buildAt)))
 const travelPhase=t<leave+4?'Back away from the printer.':t<rackAt-2.15?'Move around the workbench.':'Face the tool rack.'
 const detail=i===4?'Layer '+layer+' / '+countLayers+' · Time-lapse':data
 describe('V2  /  '+label,observer?notes:i===10?travelPhase:robotLine,'fab'+i+observer+simOn+detail,'<span>'+detail+'</span>'+(i===4?'<progress max="40" value="'+layer+'"></progress>':'')+(i===17?'<button id="rebuild">Replay build</button>':''))
}
$('evidence').addEventListener('click',e=>{if(e.target.id==='rebuild'){auto();pause(false);show(fab)}})

let physical=true,slick=true
const actual=$('actual'),surface=$('surface')
const capacityAt=mu=>2*.25*mu,weightN=.024*9.81
const cases=[.60,.45,.30]
function partRise(t){
 if(t<realLift)return 0
 if(!slick)return t<inspectReal?wristCurve(t):stroke*(1-smooth(t,setBack,releaseReal))
 if(t<=loseAt)return wristCurve(t)
 const u=(t-loseAt)/slowRate
 if(u<parting)return dropY+vy0*u-.5*slideG*u*u
 if(t<touchDown){const v=u-parting;return Math.max(0,leaveY+leaveV*v-.5*gravityReal*v*v)}
 let v=(t-touchDown)/slowRate
 for(let i=1;i<=4;i++){
 const speed=returnSpeed*cor**i,d=2*speed/gravityReal
 if(v<d)return Math.max(0,speed*v-.5*gravityReal*v*v)
 v-=d
 }
 return 0
}
function realGap(t,normal){
 if(window.previewActive?.()&&t>=take+1.28&&t<returnAt){
  return previewJawCheck((window.previewClock()-33.60)/.32)
 }
 if(!slick||t<=loseAt||t>=releaseReal+.92)return normal
 // Let the lower curved edges yield as the equator slides between them.
 const dy=T.MathUtils.clamp(wristCurve(t)-partRise(t),0,.20)
 let edge=.0658
 for(let i=0;i<=countLayers;i++){
  const y=i*span/countLayers,h=y-.20+dy
  if(Math.abs(h)<.35)edge=Math.min(edge,inside(y)-Math.sqrt(.35**2-h*h)-.00020)
 }
 const unload=smooth(t,loseAt+parting*slowRate,loseAt+.99)
 return edge+(-.0262-edge)*unload-.0238*smooth(t,releaseReal,releaseReal+.92)
}
// A counterfactual replay starts from the observed pose at incipient slip.
// Until contact is lost the two pads can provide at most 2 μ F.
function predictedRise(time,mu){
 const cap=capacityAt(mu)
 if(time<=loseAt||cap>=weightN)return wristCurve(time)
 const dt=(time-loseAt)/slowRate
 const loss=gravityReal*(1-cap/weightN)
 const cutTime=parting*Math.sqrt(slideG/loss)
 const u=Math.min(dt,cutTime),v=Math.max(0,dt-u)
 return Math.max(0,dropY+vy0*u-.5*loss*u*u+(vy0-loss*u)*v-.5*gravityReal*v*v)
}
const reference=net(work,0x6567ee)
const recorded=net(work,0xf88432)
const trackHeads=[0x625be6,0xf67738].map(c=>{const o=new T.Mesh(new T.SphereGeometry(.041,18,14),new T.MeshBasicMaterial({color:c,transparent:true}));fx.add(o);return o})
const dryLine=line([vec(-.47,0,0),vec(-.47,stroke,0)],0x6467de,.014)
const slipLine=line([vec(.47,0,0),vec(.47,dropY,0)],0xe17939,.014)
for(const l of [dryLine,slipLine])l.position.copy(work)
function chart(){
 const pts=(fn)=>Array.from({length:73},(_,i)=>{
 const t=realLift+(inspectReal-realLift)*i/72
 return [6+122*i/72,39-31*fn(t)/stroke].join(',')
 }).join(' ')
 return '<svg class="tracePlot" viewBox="0 0 136 46"><path d="M5 3V40H132" fill="none" stroke="#aab7cc"/><polyline points="'+pts(wristCurve)+'" fill="none" stroke="#6265d2" stroke-width="3" stroke-dasharray="4 3"/><polyline points="'+pts(partRise)+'" fill="none" stroke="#da7432" stroke-width="2.6"/><path id="traceCursor" d="M0 2V42" stroke="#36527b" stroke-width="1.4"/></svg>'
}
function gapFrame(t){
 const entered=t>=returnAt,studyGap=slick&&simOn&&physical
 $('testbar').hidden=!entered
 $('switches').classList.toggle('later',entered)
 const replay=studyGap&&t>=contrastAt&&t<hypothesis
 const runCase=studyGap&&t>=sweepAt&&t<inference
 const index=Math.min(2,Math.max(0,Math.floor((t-sweepAt)/caseTime)))
 const dt=t-sweepAt-caseTime*index
 const mu=cases[index],limitN=capacityAt(mu),pass=limitN>=weightN
 const phase=replay?t-contrastAt:dt
 const opacity=replay||runCase?smooth(phase,0,.34)*(1-smooth(phase,(replay?hypothesis-contrastAt:caseTime)-.52,replay?hypothesis-contrastAt:caseTime)):0
 const replayT=realLift+(inspectReal-realLift)*T.MathUtils.clamp((phase-.33)/(replay?3.1:2.28),0,1)
 reference.position.copy(work);recorded.position.copy(work)
 reference.position.y+=replay?wristCurve(replayT):predictedRise(replayT,mu)
 recorded.position.y+=partRise(replayT)
 reference.material.color.setHex(replay||pass||replayT<loseAt?0x625be6:0xe68332)
 fade(reference,opacity*.82);fade(recorded,replay?opacity*.9:0)
 fade(dryLine,replay?opacity*.84:0);fade(slipLine,replay?opacity*.84:0)
 for(const [i,dot] of trackHeads.entries()){
 dot.position.copy(i?recorded.position:reference.position);dot.position.x+=i?.47:-.47;fade(dot,replay?opacity:0)
 }
 if(third||!entered)return
 journal.hidden=true
 let title,text,data
 if(t<station){
 title='Return to bench';text='Bring V2 back to the 24 g sphere.';data='V2 attached　·　Physical trial pending'
 }else if(!physical){
 title='Physical test off';text=simOn?'The dry model passed. The real grip is unknown.':'No test has run. Enable Physical test.';data='V2 · Untested'
 }else if(t<realLift){
 title='V2  /  Physical test'
 text=t<squeezeAt?'Center V2 over the same sphere.':'Apply 0.25 N per pad.'
 data=t<contactAt?'24 g · V2 curved pads':'24 g · 0.25 N per pad'
 }else if(t<inspectReal){
 title='V2  /  Test lift'
 text=!slick?'The sphere stays between the pads.':t<loseAt?'Lift slowly and check for slip.':'The sphere slips onto the scale.'
 data=t<loseAt?'0.25 N per pad':t<stableAt?'Slow motion · 1/10 speed':slick?'Scale · 24 g':'Scale · 0 g'
 }else if(t<contrastAt){
 title='V2  /  '+(slick?'Slip detected':'Stable hold')
 text=t<releaseReal?(slick?'The sphere has settled. Inspect the pads.':t<setBack?'The dry grip holds.':'Lower the sphere onto the scale.'):'Withdraw V2 and check both pads.'
 data=slick?'Physical · Slipped':'Physical · Held'
 }else if(!slick){
 title='Dry  /  Held';text=simOn?'The real lift matches the dry prediction.':'V2 held on the dry surface.';data='<button id="other">Try slick surface</button>'
 }else if(!simOn){
 title='Physical evidence';text='The grip slipped. Could friction be lower?';data='Simulation off · Cause untested'
 }else if(t<hypothesis){
 title='Replay  /  Lift height';text=observer?'Both lifts used 0.25 N per pad.':'The dry model held. The real grip slipped.'
 data='<b class="pred">Model · Held</b>'+chart()+'<b class="obs">Real · Slip</b>'
 }else if(t<sweepAt){
 title='Hypothesis';text='Could lower friction explain the slip?';data='Keep mass, shape and force fixed'
 }else if(t<inference){
 title='Virtual replay  /  Friction'
 text=index===0?'Repeat the dry lift as a baseline.':index===1?'Lower friction. Keep the same grip force.':'Reduce friction again. Does the slip recur?'
 data=cases.map((x,j)=>{
 const scored=j<index||j===index&&dt>2.28,held=capacityAt(x)>=weightN
 return '<span class="case '+(j===index?'current ':'')+(scored?(held?'goodCase':'badCase'):'')+'">μ '+x.toFixed(2)+' '+(scored?(held?'✓ Held':'× Slip'):'…')+'</span>'
 }).join('')
 if(observer)text='Friction limit '+limitN.toFixed(3)+' N · Weight 0.235 N'
 }else{
 title='Evidence  /  V2';text=observer?'Low friction fits the evidence.':'Lower friction reproduced the slip.'
 data='<b class="goodCase">μ 0.60 ✓</b><b class="badCase">0.45 ×　0.30 ×</b><button id="againGap">Replay</button>'
 }
 if(observer&&physical&&t>=station&&t<contrastAt)data+='　·　μ '+(slick?'0.30':'0.60')
 describe(title,text,'gap'+title+text+data,'<div class="gapInfo">'+data+'</div>')
 if(replay&&$('traceCursor'))$('traceCursor').setAttribute('transform','translate('+(6+122*(replayT-realLift)/(inspectReal-realLift))+',0)')
}
let lastTrialImage
function fadeTrial(){
 lastTrialImage?.remove()
 // Crossfade the previous rendered frame when explicitly restarting a trial.
 if(t>realLift&&!matchMedia('(prefers-reduced-motion: reduce)').matches){
 const snap=lastTrialImage=document.createElement('canvas');snap.width=C.width;snap.height=C.height
 snap.getContext('2d').drawImage(C,0,0)
 snap.style.cssText='position:absolute;inset:0;width:100%;height:100%;pointer-events:none'
 $('float').append(snap)
 snap.animate([{opacity:1},{opacity:0}],{duration:270,easing:'ease-out'}).onfinish=()=>{snap.remove();if(lastTrialImage===snap)lastTrialImage=null}
 }
}
function restartProbe(keepPaused=false){
 fadeTrial()
 pause(keepPaused);show((third?test3(probeAt):probeAt)-.35)
}
function chooseSurface(value){
 if(slick===value)return
 slick=value
 $('dry').setAttribute('aria-pressed',!slick);$('slick').setAttribute('aria-pressed',slick)
 if(third){if(t>=trial&&physical)restartProbe(paused&&t<end);else show(t);return}
 if(t>=realLift&&physical)restartProbe(paused&&!['Replay','Retry'].includes(play.textContent));else show(t)
}
$('dry').onclick=()=>chooseSurface(false);$('slick').onclick=()=>chooseSurface(true)
let stayPaused=false
actual.onclick=()=>{physical=!physical;actual.setAttribute('aria-pressed',physical);if(t>=(third?test3(probeAt):probeAt)){if(physical){restartProbe(stayPaused);stayPaused=false}else{stayPaused=paused&&!['Replay','Retry'].includes(play.textContent);fadeTrial();pause(true);show(third?test3(probeAt):probeAt)}}else show(t)}
$('evidence').addEventListener('click',e=>{if(e.target.id==='other')chooseSurface(true);if(e.target.id==='againGap')restartProbe()})

let buttonJump=false
document.addEventListener('click',event=>{
 if(!event.target.closest('button'))return
 buttonJump=true
},true)
document.addEventListener('click',()=>{buttonJump=false})
function bridgeView(){
 if(!readyView||reduced.matches||preset===8||manual&&preset!==1)return
 const last=picture()
 last.size=extent
 trackingOffset=null
 viewFlight={last,start:advanceViewClock(),duration:preset===1?1500:1250}
}
function show(value){
 if(playingStep&&t<trial&&value>=trial)liveFit=slick
 if(!playingStep&&Math.abs(value-t)>.015)liveFit=null
 if(value<attempt)freshStudy=false
 third=value>=redesign && (third||slick&&simOn&&physical)
 const [stop,missing]=limit()
 if(third&&value>=at3(simulate)&&value<at3(fab)&&!simOn)value=paused&&value<t?at3(simulate)-.02:at3(fab)
 if(!simOn&&value>=simulate&&value<fab)value=paused&&value<t?simulate-.02:fab;
  const nextTime=Math.max(0,Math.min(value,stop))
 if(!window.previewActive?.()&&Math.abs(nextTime-t)>1&&(buttonJump||playingStep)&&(!viewFlight||preset===1))bridgeView()
 t=nextTime;blocked=t>=stop?missing:''
 if(t>=stop)pause(true)
 const ended=t>=stop&&!blocked
 if(play.disabled!==!!blocked)play.disabled=!!blocked;const playLabel=blocked?'Wait':ended?(t>=end?'Replay':'Retry'):paused?"Play":"Pause"
 if(play.textContent!==playLabel)play.textContent=playLabel
 now3=t;third=t>=redesign;poseAt(t);drawStory(sceneTime(t))
}
function drawStory(t){tags=[]
 let stage=t<4?0:t<scan?1:t<match?2:t<weigh?3:t<predict?4:5
 const title=['01   /   Task','02   /   Locate','03   /   Perception','04   /   Geometry','05   /   Mass','06   /   Forecast'][stage]
 let u=t-scan,v=t-match,w=t-weigh,q=t-predict
 const current=Math.min(3,Math.floor(v/1.46)),selected=w>3.04,fit=q>=4.14
 const scanning=u>=0&&u<4
 const reveal=T.MathUtils.clamp(u/4,0,1)
 for(let strip of [rgbStrip,depthStrip])strip.style.clipPath='inset(0 '+(1-reveal)*100+'% 0 0)'
 const mode=inputs.Depth?(inputs.RGB?'RGB + Depth':'Depth'):(inputs.RGB?'RGB':'No visual input')
 let sensor=inputs.RGB?'<span id="rgbSlot">RGB</span>':''
 if(inputs.Depth)sensor+='<span id="depthSlot">Depth</span>'
 if(stage===0&&inputs.Language){
 const focus=t<1.55?0:t<2.85?1:2
 describe(title,'Fit the lightest matching part without damage.','task'+focus,['Ø 40 mm sphere','Lightest','No damage'].map((v,i)=>'<span style="color:'+(i===focus?'#3559a2':'#687995')+';border-bottom:2px solid '+(i===focus?'#7499dc':'transparent')+';padding:5px 0">'+v+'</span>').join('<i>·</i>'))
 }
 if(stage===1)describe(title,'Which parts match the spherical seat?','locate','<span>Target</span><strong>Ø 40 mm</strong><i>·</i><span>Spherical seat</span>')
 if(stage===2&&!scanning&&inputs.Depth)describe(title,'Check the measured shapes against the drawing.',mode,sensor)
 else if(stage===2)describe(title,inputs.Depth?(inputs.RGB?'Combine appearance and depth.':'Depth still reveals the shapes.'):(inputs.RGB?'Appearance alone leaves the curvature uncertain.':'No visual evidence is available.'),mode,sensor||'<span>Visual inputs off</span>')
 if(stage===3&&!inputs.Depth)describe(title,"Can the curvature be verified?","nocurve","<span>Depth unavailable</span>")
 if(stage===3&&inputs.Depth){
 const count=v>3.48?2:v>2.02?1:0
 const profile=['<rect x="12" y="7" width="36" height="36" rx="3"/>','<circle cx="30" cy="25" r="17"/>','<circle cx="30" cy="25" r="17"/>','<ellipse cx="30" cy="25" rx="23" ry="13"/>'][current]
 const section=v>=5.84?'':'<svg viewBox="0 0 60 50" stroke-width="2.2" fill="none" stroke="'+(inputs.RGB?['#506cb2','#ea8e28','#ea8e28','#b56ec7'][current]:'#486481')+'">'+profile+'<circle cx="30" cy="25" r="17" stroke="#1b887a" stroke-dasharray="4 3"/></svg>'
 describe(title,v<5.84?'Compare each shape with the seat profile.':'Two spheres fit. Which is lighter?', 'geo'+count+current+(v>=5.84)+inputs.RGB,'<span><svg viewBox="0 0 60 50" fill="none" stroke="#4f71be" stroke-width="1.7"><circle cx="30" cy="21" r="17"/><ellipse cx="30" cy="21" rx="8" ry="17"/><path d="M4 27H14 Q30 54 46 27H56V45H4Z"/></svg>Ø 40 mm</span>'+section+'<i>·</i>'+(v<5.84?'<span>Part '+(current+1)+' / 4</span><i>·</i><b class="matchCount">'+count+' fit</b>':'<span>4 parts</span><i>→</i><strong>2 fit</strong>'))
 }
 if(stage===4&&!inputs.Scale)describe(title,'Both spheres fit. Which is lighter?','noscale','<span>Mass unavailable</span>')
 if(stage===4&&inputs.Scale)describe(title,selected?'Choose 24 g.':'Same shape. Compare the scale readings.','mass'+(selected?3:w>2.37?2:w>.85?1:0),selected?'<strong>92 g</strong><i>&gt;</i><strong style="color:#18776e">24 g ✓</strong><span>Selected</span>':'<strong>'+(w>.85?'92 g':'—')+'</strong><i>vs</i><strong>'+(w>2.37?'24 g':'—')+'</strong>')
 if(stage===5&&t<attempt)describe(title,fit?'The sphere fits. Will the grip hold?':'Preview the fit before picking up the part.','future'+fit,fit?'<span style="color:#18776e">✓ Geometric fit</span><i>·</i><span>Grip stability ?</span><i>·</i><span>Damage ?</span>':'<span>Physical part on scale</span><i>→</i><span style="color:#6856ad">Virtual fit test</span>')
 if(t>=attempt&&t<learn){
 let [phase,line,detail]=t<closing?['First attempt','Align the flat pads with the selected sphere.','V1　·　Parallel gripper']:
 t<slip?['First attempt','Close the pads and lift gently.','V1　·　0.25 N per pad']:
 t<withdraw+.55?['First attempt','The sphere slips onto the scale.',t<settled?'Slow motion　·　1/6 speed':'V1 · Slip detected']:
 ['Prediction gap',observer?'The sphere fits the seat, but V1 lost its grip.':'The shape fits. Why did the grip fail?',null]
 describe(phase,line,line+detail,detail===null?'<div class="cause"><b class="planned">Planned lift</b><i>·</i><b class="slipped">↓ Actual slip</b></div>':'<span>'+detail+'</span>')
 }
 learnFrame(t);forceFrame(t);memoryFrame(t);studyFrame(t);designFrame(t);simulateFrame(t);fabFrame(t);gapFrame(t);if(third&&now3<carry)v3Frame(now3,t);$("foot").classList.toggle("reviewing",t>=review&&t<evolve)
 const chapter=t>=evolve?2:t>=learn?1:0
 if($('brand').dataset.chapter!==String(chapter)){$('brand').dataset.chapter=chapter;$('brand').innerHTML='<small>0'+(chapter+1)+'　/　03</small>'+['Understand','Learn','Evolve'][chapter]}
 const transition=blocked||paused?1:1-.20*Math.exp(-((Math.min(Math.abs(now3-learn),Math.abs(now3-evolve),Math.abs(now3-redesign))/.26)**2))
 $('summary').style.opacity=transition;$('brand').style.opacity=1;$('evidence').style.opacity=transition
 if(blocked==='Touch'){headerStep='Touch off　/　Paused';headerLine=observer?'Only the observer sees the estimate. Enable Touch.':'The grip holds. Enable Touch to check pressure.'}
 else if(blocked&&blocked!=="Memory"&&blocked!=="Simulation"&&blocked!=="Physical")describe('Awaiting '+blocked,{'RGB or Depth':'No visual input is available.',Language:'What task should the robot perform?',Depth:'The seat curvature needs a depth check.',Scale:'Both spheres fit. Which is lighter?'}[blocked],blocked,'<span>Enable '+blocked+' to continue</span>')
 if(!inputs.Language&&t<1)describe('Task','Waiting for an instruction.','wait','')
 $('cross').hidden=!observer||!(t<scan||t>=weigh&&t<predict||t>=touch&&t<open)
 const st=trialTime(t);let reading=t>raise+.055&&t<supported?'0 g':t>=supported&&t<open?'—':st>lift+.065&&st<impact?'0 g':st>=impact&&st<settled+.14?'—':'24 g'
 if(t>=realLift+.045)reading=slick?(t<touchDown?'0 g':t<stableAt?'—':'24 g'):(t<releaseReal?'0 g':'24 g')
 if(third)reading=now3>=carry||height3(now3)>.0001?"0 g":"24 g"
 if(lastScale!==inputs.Scale+reading+fontRevision){
 lastScale=inputs.Scale+reading+fontRevision
 readouts.forEach((o,i)=>{let c=labels[i+1];c.fillStyle='#192940';c.fillRect(0,0,320,90);c.fillStyle='#b6ffef';c.fillText(inputs.Scale?['92 g',reading][i]:'—',160,72);o.material.map.needsUpdate=true})
 }
 for(let [j,o] of cuts.entries()){
 o.visible=observer&&(t<scan||t>=weigh&&t<predict);o.quaternion.copy(cam.quaternion)
 o.position.copy(centers[j+1]).addScaledVector(vec(0,0,1).applyQuaternion(cam.quaternion),.353)
 }
 const startGlow=inputs.Language?smooth(t,.3,1.28)*(1-smooth(t,5.4,7.15)):0
 const preview=1-smooth(t,attempt,attempt+.6)
 fade(dest,Math.max(startGlow,smooth(q,0,.6))*preview);dest.material.color.setHex(fit?mint:sky)
 fade(outline,startGlow*.85)
 if(startGlow>.5)tag(seatTag,seat.clone().add(vec(0,.39,0)),'Target · Ø 40 mm')
 const active=scanning&&(inputs.Depth||inputs.RGB)
 let x=-6.15+5.71*T.MathUtils.clamp(u/4,0,1)
 sweep.position.set(x,0,4.41);scanPlane.position.set(x,1.51,3.9)
 fade(sweep,active?.78:0);fade(scanPlane,active?.14:0)
 for(let {i,c,base,border,template,rim,tag:label} of drawings){
 let isBall=i===1||i===2,focused=stage===3&&current===i&&v<5.84&&inputs.Depth&&!blocked,done=v>i*1.46+.56&&inputs.Depth
 let color=stage===4&&selected&&i===2||stage===5&&i===2?mint:done?(isBall?sky:amber):sky
 let glow=stage===2&&(inputs.Depth||inputs.RGB)&&x>c.x-.55?.68:stage===3&&!blocked?(focused?1:done?(isBall?.9:.18):0):stage>=4&&isBall?(selected?(i===2?1:0):.94):0
 base.material.color.setHex(color);fade(base,glow*(1-smooth(t,attempt,attempt+1.5)))
 rim.material.color.setHex(color);template.material.color.setHex(color)
 const blend=focused?smooth(v-current*1.46,.16,.58)*(1-smooth(v-current*1.46,1.25,1.46)):0;fade(template,blend*.43);fade(rim,blend*.94)
 let cloud=clouds[i];if(t>=measure&&i===2){
 let strength=smooth(t,measure,measure+.45)*(1-smooth(t,measure+1.65,align))
 fade(cloud.back,.54*strength);fade(cloud.o,strength)
 }else{fade(cloud.back,stage===2&&inputs.Depth?smooth(x,c.x-.45,c.x+.33)*.46:0);fade(cloud.o,stage===2&&inputs.Depth?smooth(x,c.x-.45,c.x+.33)*.97:0)
 }
 fade(border,active&&inputs.RGB&&x>c.x-.48&&x<c.x+.8?.94:0)
 let pos=c.clone().add(vec(0,.45,0))
 if(stage===3&&!blocked&&done&&(isBall&&v>=5.84||focused))tag(label,pos,isBall?'✓ Fit':'Mismatch',isBall?'good':'bad')
 if(stage===4&&isBall&&inputs.Scale&&(i===1?w>.85:w>2.37))tag(label,pos,i===1?'92 g':'24 g',selected&&i===2?'good':'')
 
 }
 let progress=smooth(q,.3,4.14)
 ghost.position.copy(route.getPointAt(progress));shell.position.copy(ghost.position)
 fade(ghost,smooth(q,0,.35)*preview*.91);fade(shell,smooth(q,0,.35)*preview*.53)
 ghost.material.color.setHex(fit?0x199e91:0x7056dc)
 dots.children.forEach((d,i)=>fade(d,q>0&&i/40<progress?.85*(1-smooth(q,3.85,4.7)):0))
 if(fit&&t<attempt)tag(seatTag,ghost.position.clone().add(vec(0,.41,0)),fit?'Fit ✓':'Preview',fit?'good':'')
 storyMarks(now3);if(now3>=carry)assemblyFrame(now3);else fade(aim,0)
 timeline();paceHeader();syncDock()
 commitHeading();window.inlineStatus?.();window.labTime=now3
 render(playingStep)
}
function pause(v){if(v!==paused)window.mobilePlayback?.();if(paused&&!v)last=performance.now();paused=v;if(!v)wakePlayback();window.inlineStatus?.();play.textContent=v?'Play':'Pause'}
const nav=document.querySelector('nav')
let orbitX=0,orbitY=0
// The west wall is foreground when the camera follows the approach from outside.
const west=S.children.filter(o=>o===pane||/^(Casement|Bead|Glazing trim|Edge cap|Apron|Wall)/.test(o.name)&&new T.Box3().setFromObject(o).max.x<-7.55)
for(const o of west)o.layers.enable(3)
// Separate story time from view time so that returning to the shot works while paused.
const reduced=matchMedia('(prefers-reduced-motion: reduce)')
const lensButtons=[...nav.querySelectorAll('button')]
const backView=document.createElement('button')
backView.id='backView';backView.textContent='↶  Auto view';backView.hidden=true
backView.title='Return to the automatic camera';$('float').append(backView)
let preset=0,viewFlight=null,baseAz=0,baseEl=0,zoomGoal=1,zoomTime=0,readyView=false
const viewList=[null,[.19,.29,4.79,0,2.13,0],[-.89,.49,4.3,-2.35,2.38,-3.11],[-.16,.61,3.85,5.88,1.84,-1.32],[.108,.23,4.95,-5.756,2.54,-4.01],[-.32,.43,3.78,4.78,1.94,3.53],[-.12,.38,4.08,-2.04,1.63,3.84],[1.214,.177,5.77,-7.57,2.84,.16]]
const goalFocus=vec(),autoFocus=vec();let goalExtent=1;let trackingOffset=null
const picture=()=>({focus:target.clone(),az:a,el:b,size:extent/k})
function indicate(){
 window.cameraChanged?.()
 const altered=manual||Math.abs(orbitX)+Math.abs(orbitY)>.002||Math.abs(zoomGoal-1)>.002
 backView.hidden=!altered
 pin.classList.toggle('selected',preset===8)
 pin.setAttribute('aria-pressed',preset===8)
 for(let i=0;i<8;i++)lensButtons[i].setAttribute('aria-pressed',i===preset&&(manual||!altered))
 lensButtons.forEach((o,i)=>o.classList.toggle('selected',i<8&&i===preset&&(manual||!altered)))
}
function chooseView(i){
 const last=picture()
 const distance=i===0?last.focus.distanceTo(autoFocus):i===1?last.focus.distanceTo(bot.position):last.focus.distanceTo(vec(...viewList[i].slice(3)))
 const duration=1000+Math.min(950,105*distance+220*Math.abs(Math.log(k)))
 preset=i;manual=i!==0;orbitX=orbitY=0;trackingOffset=null
 viewFlight=readyView&&!reduced.matches?{last,start:advanceViewClock(),duration}:null
 zoomGoal=k=1
 indicate();nav.classList.remove('open');scheduleView()
}
function auto(){chooseView(0)}
let viewNow=0,viewStamp=0
function advanceViewClock(){
 const now=performance.now()
 if(viewStamp&&!document.hidden&&!lostGPU)viewNow+=Math.min(55,Math.max(0,now-viewStamp))
 viewStamp=now
 return viewNow
}
function finishView(){
 const stamp=advanceViewClock()
 autoFocus.copy(target)
 if(manual){
 const [az,el,size,x,y,z]=viewList[preset]
 a=az;b=el;extent=size
 if(preset===1){
 // Keep the robot as the anchor, with room on the working side.
 const hand=bot.localToWorld(flange.position.clone())
 target.set(bot.position.x,2.10,bot.position.z+.14).lerp(hand,.23)
 const carryWeight=smooth(now3,carry,transport)*(1-smooth(now3,clearSeat,verifySeat))
 const rackWeight=smooth(now3,parked,unloadV2)*(1-smooth(now3,pickV3,secure))
 const workWeight=smooth(sceneTime(now3),arrive-2,run)*(1-smooth(sceneTime(now3),fab,toPrinter+1.8))
 const stageTime=sceneTime(now3)
 const printing=smooth(stageTime,controlsAt-2.4,start)*(1-smooth(now3,third?at3(built):built,third?queue:ship))
 const onTray=third?smooth(now3,offV2,sendV3)*(1-smooth(now3,sendV3+across-ship,pickV3)):smooth(stageTime,built,ship)*(1-smooth(stageTime,across,leave))
 target.lerp(autoFocus,.35*workWeight+.16*rackWeight+.32*printing+.29*onTray)
 a-=1.04*workWeight
 b+=.085*workWeight+.16*printing+.2*onTray
 
 extent=5.25+.5*carryWeight+.75*rackWeight+.63*workWeight+.66*printing+1.04*onTray
 }
 else target.set(x,y,z)
 }
 baseAz=a;baseEl=b
 goalFocus.copy(target);goalExtent=extent
 a=T.MathUtils.clamp(a+orbitX,-1.42,1.25)
 b=T.MathUtils.clamp(b+orbitY,.025,1.34)
 if(trackingOffset){
 const u=1-smooth(stamp,trackingOffset.start,trackingOffset.start+880)
 target.addScaledVector(trackingOffset.delta,u)
 extent*=Math.exp(trackingOffset.scale*u)
 if(u===0)trackingOffset=null
 }
 if(viewFlight){
 const {last,start,duration}=viewFlight,q=smooth(stamp,start,start+duration)
 const reveal=viewFlight.modeOnly?0:Math.min(2.7,last.focus.distanceTo(target)*.38)
 target.lerp(last.focus,1-q)
 a=last.az+(a-last.az)*q;b=last.el+(b-last.el)*q
 extent=Math.exp(Math.log(last.size)*(1-q)+Math.log(extent)*q)+reveal*4*q*(1-q)
 if(q>=1)viewFlight=null
 }
 if(k!==zoomGoal){
 const dt=Math.max(0,stamp-zoomTime)
 k+=(zoomGoal-k)*(1-Math.exp(-dt/78));zoomTime=stamp
 if(Math.abs(zoomGoal-k)<.001)k=zoomGoal
 }
 if(paused&&(viewFlight||trackingOffset||k!==zoomGoal))scheduleView()
 readyView=true
}
const pin=document.createElement('button')
pin.textContent='Lock view';pin.title='Hold this framing while the story continues'
nav.insertBefore(pin,lensButtons[8])
pin.onclick=()=>{
 const view=picture()
 viewList[8]=[view.az,view.el,view.size,view.focus.x,view.focus.y,view.focus.z]
 chooseView(8);viewFlight=null
}
function interruptView(){
 if(!viewFlight)return
 viewFlight=null
 orbitX=a-baseAz;orbitY=b-baseEl
 // Retain the active tracking mode when a drag takes over from a transition.
 trackingOffset={delta:target.clone().sub(goalFocus),scale:Math.log(extent/goalExtent),start:advanceViewClock()}
}
window.orbitBy=(dx,dy)=>{
 interruptView()
 const clamp=T.MathUtils.clamp
 orbitX=clamp(clamp(baseAz+orbitX,-1.42,1.25)+dx,-1.42,1.25)-baseAz
 orbitY=clamp(clamp(baseEl+orbitY,.025,1.34)+dy,.025,1.34)-baseEl
 indicate()
}
window.lensZoom=v=>{
 if(!Number.isFinite(v)||v<=0)return
 interruptView()
 if(k===zoomGoal)zoomTime=advanceViewClock()
 zoomGoal=T.MathUtils.clamp(zoomGoal*v,.65,3)
 if(reduced.matches||pts.size>1)k=zoomGoal
 indicate();scheduleView()
}
backView.onclick=auto
indicate()
lensButtons[0].textContent='Auto'
lensButtons[1].textContent='Follow'
lensButtons[1].title='Keep the robot in frame'
lensButtons.forEach((o,i)=>o.onclick=()=>{if(i<8)chooseView(i);else window.lensZoom(i===8?.83:1.2)})
// Fit the projected room envelope, including the plinth and both walls.
function labOverview(){
 const ratio=C.clientWidth/C.clientHeight
 const az=.235, el=.28
 const w=16.4*Math.cos(az)+10.8*Math.sin(az)
 const h=6.24*Math.cos(el)+(16.4*Math.sin(az)+10.8*Math.cos(az))*Math.sin(el)
 const size=Math.max(h/.91,w/(ratio*.94))/Math.max(1,2/ratio)
 return [0,2.40,0,az,el,size]
}
// Keep the west window in view. Elevation clears the robot's head.
function cadView(fit){
 return [-2.42,2.45,-3.3,-.19,.52,fit(5.1,6.32)]
}
window.composeView=()=>{
 const t=sceneTime(now3)
 cam.near=.01
 if(window.previewFraming?.()){finishView();return}
 const wide=smooth(C.clientWidth/C.clientHeight,1.35,2)
 const fit=(portrait,landscape)=>portrait+(landscape-portrait)*wide
 const bench=labOverview()
 const grip=bench
 const cad=cadView(fit)
 const print=labOverview()
 
 const seatView=[.32,2.45,3.65,.22,.435,fit(4.48,6.12)]
 const contact=[-2.15,2.48,3.40,.02,.33,fit(4.46,5.84)]
 let pose=bench
 // Story follows the compressed clock. Retain some source-time tracking
 // so that the chassis stays in frame through changes in playback speed.
 const story=storyMode
 const earlier=(cue,seconds)=>story?sourceTime(shortTime(cue)-seconds):cue-seconds
 function travel(q,r=.25){
  const v=Math.min(q,1-q),d=(v<r?v*v*v/(r*r)*(1-v/(2*r)):v-r/2)/(1-r)
  return q>.5?1-d:d
 }
 function move(from,to,next,route){
  if(now3<=from)return
  if(now3>=to){pose=next;return}
  const phase=(now3-from)/(to-from)
  const q=story ? .15*phase+.85*(shortTime(now3)-shortTime(from))/(shortTime(to)-shortTime(from)):phase
  const ramp=route==='cad' ? .20 : route ? (story ? .21 : .26) : (story ? .28 : .34)
  const u=travel(q,ramp)
  const start=pose
  pose=start.map((v,i)=>v+(next[i]-v)*u)
  if(!route)return
  if(route==="home"||route==="dock")pose[1]+=(fit(.18,route==="home" ? .8:.51))*Math.sin(Math.PI*q)**2
  const offset=bot.position.x-pose[0]
  // Blend a lateral correction into the moving portion only.
  const follow=(gain,inEnd,outStart,bias=0)=>{
   const weight=smooth(q,0,inEnd)*(1-smooth(q,outStart,1))
   pose[0]+=weight*gain*(offset+bias)
  }
  if(route==='printer'){
   pose[0]=start[0]+(next[0]-start[0])*travel(Math.max(0,story?(q-.075)/.925:(q-.10)/.90),story ? .19:.21)
  }else if(route==='dock'){
   follow(.13,.43,.58,.08)
  }else if(route==='home'){
   pose[0]=start[0]+(next[0]-start[0])*travel(Math.min(1,Math.max(0,story?(q-.115)/.825:(q-.15)/.80)),story ? .165:.18)
   pose[0]+=(story ? .11:.135)*(bot.position.x-pose[0])*Math.sin(Math.PI*q)**2
  }

 }
 move(story?earlier(predict,1.15):predict,closing-1,contact)
 move(settled+1,learn+9,bench)
 for(const v3 of [false,true]){
  const design=v3?at3:x=>x, test=v3?test3:x=>x
  move(design(evolve),earlier(design(run),story ? .58:.85),cad,'cad')
  move(design(fab),story?sourceTime(shortTime(design(controlsAt)) + 1.55):design(controlsAt)+.75,print,'printer')
 }
 move(swing,approachSeat,seatView)
 move(verifySeat,earlier(end,3.25),bench)
 target.set(...pose.slice(0,3));a=pose[3];b=pose[4];extent=pose[5]

 finishView()
}
window.cutaway=()=>{
 const hide=a<-.31&&target.x>-4.2&&Math.cos(b)>.36
 for(const o of west)o.layers.set(hide?3:0)
}
for(let event of ['wheel','pointerdown'])C.addEventListener(event,()=>{nav.classList.remove('open')},{capture:true})
$('explore').onclick=()=>nav.classList.toggle('open')
for(let name of Object.keys(inputs)){
 let o=document.createElement('button');o.textContent=name;o.setAttribute('aria-pressed','true');$('switches').appendChild(o)
 o.onclick=()=>{
 inputs[name]=!inputs[name];o.setAttribute('aria-pressed',inputs[name])
 const cue={Language:0,RGB:scan,Depth:scan,Scale:weigh,Touch:forceStart}[name]
 const resume=blocked&&(blocked===name||blocked.includes(name))
 const back=t>=cue&&(resume||!inputs[name]||name==='RGB')&&!(name==='RGB'&&t>=learn&&inputs.Depth)
 const keepPause=paused&&!resume&&!back
 if(name==='Touch'&&resume){pause(false);show(check);return}
 pause(keepPause);show(back?cue:t)
 }
}
$('switches').append(toggle,simButton)
for(let name of ['robot','observer'])$(name).onclick=()=>{
 observer=name==='observer';$('robot').setAttribute('aria-pressed',!observer);$('observer').setAttribute('aria-pressed',observer);show(t)
}
$('reset').onclick=()=>{auto();nav.classList.remove("open");pause(false);show(0)}
play.onclick=()=>{chosenArea=null;if(blocked)return;focusTrial=-1;historyKey='';if(t<end&&t>=limit()[0]&&t>=returnAt){restartProbe();return}if(t>=end){auto();nav.classList.remove("open");pause(false);show(0)}else pause(!paused)}
// Source time is authoritative for animation, cameras and experiment gates.
// Integrate a positive, eased playback speed once. Switching views only changes the readout.
const pacing=[
 [0,1.25],[4,2.5],[scan,1.68],[match,1.52],[weigh,1.35],[predict,1.62],
 [attempt,1.84],[closing,1.13],[lift,1],[settled,1.26],[learn,1.43],
 [recall,1.58],[measure,2.1],[retry,1.33],[lift+delay,1.04],[settled+delay,1.95],
 [compare,1.6],[forceStart,2.12],[touch,1.12],[supported,1.78],[review,1.72],[study,1.62],
 [evolve,1.63],[depart,2.74],[arrive,1.8],[run,2.45],[profileAt,1.84],[simulate,1.96],
 [balanceAt,1.55],[testLift,1.6],[heldAt,1.93],[fab,2.24],[toPrinter,2.85],
 [controlsAt,1.9],[start,2.18],[buildAt+.38,4.2],[built-.55,2.22],[ship,1.78],
 [fitAt,1.38],[latched,1.74],[leave+1,3.12],[rackAt-2.6,1.95],[releaseAt-.5,1.38],
 [drop+.6,2.05],[lockAt-.57,1.31],[take+.7,1.8],[cycle,2.18],[returnAt,2.03],
 [crossRoom-.45,3.24],[station-3.3,2.1],[probeAt,1.86],[squeezeAt,1.24],
 [realLift-.36,1],[stableAt,1.34],[setBack,1.71],[contrastAt,1.42],[hypothesis,1.38],
 [sweepAt,1.72],[inference,1.54],[redesign,1.7],[at3(depart),3.1],[at3(arrive),2.2],
 [at3(run),2.66],[at3(profileAt),2.08],[at3(curveAt),1.75],[at3(simulate),2.5],
 [at3(balanceAt),1.62],[at3(testLift),1.95],[at3(fab),2.25],[at3(toPrinter),3.22],
 [at3(controlsAt),2.28],[at3(buildAt)+.55,4.5],[at3(built)-.55,2.18],[queue+1,3.72],
 [parkV2-2.6,1.93],[unbolt-.65,1.4],[parked+.95,2.1],[parked+4.1,3.2],
 [unloadV2-2,1.7],[offV2,1.88],[sendV3-.7,2],[sendV3+across-ship-.7,1.67],
 [sendV3+fitAt-ship,1.39],[pickV3-1,1.86],[pickV3+1.8,3.2],[secure-4.25,2.03],
 [secure-.84,1.38],[test3(take)+1,2.16],[test3(crossRoom)-1,3.45],
 [test3(station)-3.6,2.18],[test3(probeAt),1.92],[test3(squeezeAt),1.35],
 [trial-.36,1.13],[trial+2.65,1.53],[carry,1.66],[swing,1.54],[transport,1.79],
 [steer,1.62],[approachSeat,1.4],[descend,1.28],[easeOut-.5,1],[clearSeat,1.46],
 [verifySeat,1.28],[logAt,1.45],[saved,1.35]]
// Leave breathing room when a shot changes heading or focus distance.
const transitions=[
 ...[controlsAt-1,buildAt-1,leave+.5,at3(controlsAt)-1,at3(buildAt)-1,parked+2.5,sendV3+3.8,pickV3+3.3,arrive-1.8,at3(depart)+1].map(x=>[x,2.6,1.62]),
 [sendV3+fitAt-ship+2,2.8,1.46],[pickV3,3,1.52],[releaseAt,2,1.3],[unbolt,2,1.3],[secure,2,1.25],[lockAt,2,1.25],
 [fab+2.1,2,2.04],[at3(fab)+2.1,2,2.04],
 [controlsAt-1.2,1.95,2.42],[at3(controlsAt)-1.2,1.95,2.42],
 [at3(arrive)-1.2,1.65,2.48],[at3(built)+1.8,1.55,2.22],
 [parked+2.45,1.78,2.05],[sendV3-1.9,1.5,1.89],[pickV3,1.8,1.98],
 [test3(take)+1.53,1.7,1.9],[test3(returnAt)+1.78,1.66,1.95],
 [returnAt+1.7,1.7,1.98],[take+1.55,1.7,1.94]]
const paceTicks=Math.ceil(end*100),stepTime=end/paceTicks,elapsed=new Float64Array(paceTicks+1)
for(let i=1,j=1;i<=paceTicks;i++){
 const x=(i-.5)*stepTime
 while(j<pacing.length&&x>pacing[j][0]+.8)j++
 let v=pacing[j-1][1]
 for(let z=j;z<pacing.length&&pacing[z][0]-.8<x;z++){
 const [cue,next]=pacing[z]
 const w=Math.min(.8,(cue-pacing[z-1][0])*.47,((pacing[z+1]?.[0]??end)-cue)*.47)
 v+=(next-v)*smooth(x,cue-w,cue+w)
 }
 // Shorten the repeated parts most. Keep the slip and seating physics at source speed.
 const weight=smooth(v,1.05,1.85)
 v*=1+(.06+.09*weight)*smooth(v,1,1.32)*(1-smooth(v,3,5))
 for(const [center,width,limit] of transitions){
 const d=Math.abs(x-center)
 if(d<width&&v>limit)v=limit+(v-limit)*smooth(d,width*.38,width)
 }
 // Fast travel is limited to straight runs. Only stationary printing can exceed it.
 const printing=Math.max(...[0,at3(buildAt)-buildAt].map(offset=>smooth(x-offset,buildAt,buildAt+1.4)*(1-smooth(x-offset,built-1.6,built))))
 const cap=2.55+2*printing
 v=Math.min(v,cap)
 elapsed[i]=elapsed[i-1]+stepTime/v
}
const storyLength=elapsed[paceTicks]
function shortTime(x){
 const u=T.MathUtils.clamp(x/stepTime,0,paceTicks),i=Math.min(paceTicks-1,Math.floor(u))
 return elapsed[i]+(elapsed[i+1]-elapsed[i])*(u-i)
}
function sourceTime(s){
 if(s<=0)return 0
 if(s>=storyLength)return end
 let i=0,j=paceTicks
 while(j-i>1){const mid=(i+j)>>1;if(elapsed[mid]<=s)i=mid;else j=mid}
 return stepTime*(i+(s-elapsed[i])/(elapsed[j]-elapsed[i]))
}
let storyMode=location.hash!=='#explore'&&location.hash!=='#test'
const paceBar=$('paceBar')
for(const key of ['reset','play','seek','clock','speed'])paceBar.appendChild($(key))
const stampTime=s=>Math.floor(s/60)+':'+String(Math.floor(s%60)).padStart(2,'0')
function timeline(){
 const x=storyMode?shortTime(t):t,total=storyMode?storyLength:end
 if(+seek.max!==total)seek.max=total
 seek.value=x
 const text=stampTime(x)+' / '+stampTime(total)
 if($('clock').textContent!==text){$('clock').textContent=text;seek.setAttribute('aria-valuetext',text)}
 if($('storyMode').getAttribute('aria-pressed')===String(storyMode))return
 $('storyMode').setAttribute('aria-pressed',storyMode)
 $('fullMode').setAttribute('aria-pressed',!storyMode)
}
function changeMode(value){
 if(value===storyMode)return
 if(!manual&&!reduced.matches&&readyView&&!viewFlight){
  bridgeView()
  if(viewFlight){viewFlight.duration=480;viewFlight.modeOnly=true}
 }
 storyMode=value;last=performance.now();show(t)
}
$('storyMode').onclick=()=>changeMode(true)
$('fullMode').onclick=()=>changeMode(false)
const trayRow=$('row'), sceneDock=$('player')
trayRow.insertAdjacentHTML('afterbegin','<div class="seg" id="tabs"><button id="toolsTab" aria-controls="switches testbar">Controls</button><button id="sceneTab" aria-controls="player">Scenes</button></div>')
sceneDock.insertAdjacentHTML('afterbegin','<button id="intro">Start</button>')
sceneDock.insertAdjacentHTML('beforeend','<button id="buildJump">Print</button><button id="testJump">Test</button><button id="v3Jump">V3</button><button id="fitJump">Fit</button>')
for(const id of ['intro','jump','learnJump','forceJump','memo','designJump','buildJump','testJump','v3Jump','fitJump'])sceneDock.append($(id))
for(const [id,at] of [['intro',0],['buildJump',fab],['testJump',returnAt],['v3Jump',redesign],['fitJump',test3(probeAt)]]){
 $(id).onclick=()=>{chosenArea=null;focusTrial=-1;jumpCamera();pause(false);show(at)}
}
$('designJump').textContent='Evolve'
function chooseTray(scenes){
 trayRow.classList.toggle('scenes',scenes)
 $('toolsTab').setAttribute('aria-pressed',!scenes)
 $('sceneTab').setAttribute('aria-pressed',scenes)
}
$('toolsTab').onclick=()=>chooseTray(false)
$('sceneTab').onclick=()=>chooseTray(true)
chooseTray(false)
const notes=['Read the assembly task','Identify parts by color','Measure geometry and alignment','Compare the mass of both spheres','Check pressure during the second trial','Store and recall trial results','Verify the design before printing','Run the physical grasp test']
const gates=[...$('switches').children,$('actual')]
gates.forEach((el,i)=>{el.title=notes[i]})
for(const [id,note] of Object.entries({robot:'Show what the robot knows',observer:'Reveal hidden measurements',dry:'Dry surface · higher friction',slick:'Slick surface · lower friction',reset:'Restart from the task',speed:'Cycle playback speed · 1×, 0.5×, 1.5×',explore:'Camera modes and viewpoints',fitJump:'V3 grasp and assembly',memo:'Review trial results',testJump:'V2 physical test',forceJump:'Test grip force',learnJump:'Learn from the first slip'}))$(id).title=note
const sceneStarts=[0,attempt,learn-.48,forceStart-1.3,review-1.2,evolve-2,fab,returnAt,redesign,test3(probeAt)]
let lastDock='',lastBlock=''
function syncDock(){
 const i=sceneStarts.filter(x=>t>=x).length-1
 const key=[i,blocked,physical,slick,simOn,third,storyMode].join('/')
 if(blocked&&blocked!==lastBlock){nav.classList.remove("open");chooseTray(false)}
 lastBlock=blocked
 if(lastDock===key)return
 lastDock=key
 gates.forEach(el=>el.classList.toggle('needed',!!blocked&&blocked.includes(el.textContent.split(' ')[0])))
 ;[...sceneDock.children].forEach((el,j)=>el.setAttribute('aria-current',i===j?'step':'false'))
 $('fitJump').disabled=!third&&(!physical||!slick||!simOn)
 $('fitJump').title=$('fitJump').disabled?'Enable Simulation, Physical test and Slick to reach V3':'V3 grasp and assembly'
 $('v3Jump').disabled=$('fitJump').disabled
 $('v3Jump').title=$('fitJump').disabled?$('fitJump').title:'Redesign for lower friction'
 $('play').title=blocked?'Enable '+blocked+' to resume':'Play or pause'
 $('seek').style.setProperty('--learn',100*(storyMode?shortTime(learn)/storyLength:learn/end)+'%')
 $('seek').style.setProperty('--evolve',100*(storyMode?shortTime(evolve)/storyLength:evolve/end)+'%')
}
// Scene replay keeps explicit tracking or a locked composition.
function jumpCamera(){
 chosenArea=null;focusTrial=-1;historyKey='';lastBlock=''
 nav.classList.remove('open')
 if(preset===1||preset===8)return
 auto()
}
nav.id='cameraOptions'
nav.setAttribute('aria-label','Camera modes and zoom')
trayRow.after(nav)
const cameraButton=$('explore')
cameraButton.setAttribute('aria-controls',nav.id)
function cameraState(){
 const visible=nav.classList.contains('open')
 cameraButton.setAttribute('aria-expanded',visible)
 cameraButton.textContent=visible?'Camera ⌃':'Camera ⌄'
 if(visible&&document.activeElement===cameraButton&&cameraButton.matches(':focus-visible'))nav.querySelector('button').focus()
}
new MutationObserver(cameraState).observe(nav,{attributes:true,attributeFilter:['class']})
cameraState()
document.addEventListener('click',event=>{
 if(!nav.contains(event.target)&&event.target!==cameraButton)nav.classList.remove('open')
},true)
document.addEventListener('keydown',event=>{
 if(event.key==='Escape'&&nav.classList.contains('open')){
 nav.classList.remove('open');cameraButton.focus()
 }
})
nav.addEventListener('click',()=>{if(!nav.classList.contains('open'))cameraButton.focus({preventScroll:true})})
$('toolsTab').title='Experiment inputs and test conditions'
$('sceneTab').title='Replay from a selected scene'

function paceHeader(){
 if(blocked||focusTrial>=0||chosenArea!==null)return
 const x=t
 function cue(name,robotLine,observerLine){
 headerStep=name;headerLine=observer&&observerLine?observerLine:robotLine
 }
 function line(text){headerLine=text}
 if(x>=squeezeAt&&x<loseAt&&physical&&slick)return line('Grip at 0.25 N per pad and lift.')
 if(x>=parkV2&&x<parked)return line('Seat V2, then unlock the wrist.')
 if(x>=easeOut&&x<clearSeat)return line('Seat the sphere before releasing it.')
 if(x>=rackAt&&x<drop+.38)return line('Support V1 before unlocking the wrist.')
 if(x>=drop+.38&&x<take+.22)return line('Align the wrist and lock V2.')
 if(x>=take+.22&&x<returnAt)return line('Lift V2 and test both jaws.')
 if(x>=across&&x<leave&&storyMode)return cue('V2  /  Assembly','Seat both pads and secure the latches.')
 if(x>=slip+delay&&x<compare&&!storyMode)return line('The centered grip also slips.')
 if(x>=testLift&&x<heldAt+1.55&&simOn&&!storyMode)return line('Lift and check for drift.')
 if(x>=at3(testLift)&&x<at3(heldAt)+1.55&&simOn&&!storyMode)return line('Lift and check for drift.')
 if(x>=carry&&x<swing)return line('Lift clear and back away.')
 if(x>=sweepAt&&x<inference&&simOn&&physical&&slick&&storyMode)return line('Reduce friction at the same grip force.')
 if(x>=approachSeat&&x<descend&&storyMode)return line('Align with the seat.')
 if(x>=clearSeat&&x<verifySeat&&storyMode)return line('Withdraw and check the fit.')
 
 if(x>=across&&x<latched)return line('Guide both pads into the drive.')
 if(x>=scan+4&&x<weigh&&!storyMode&&inputs.Depth&&inputs.RGB)return line('Compare the parts with the seat.')
 if(x>=test3(squeezeAt)&&x<trial&&physical)return line('Match V2’s force.')
 if(x>=match&&x<weigh&&inputs.Depth&&inputs.RGB)return line('Compare the parts with the seat.')
 if(!storyMode)return
 for(const map of [v=>v,at3]){
 const id=map===at3?'V3':'V2'
 if(x>=map(arrive)&&x<map(profileAt))return cue(id+'  /  Contact',id==='V2'?'Find the two pressure peaks.':'Review the slip at low friction.')
 if(x>=map(profileAt)&&x<map(simulate))return cue(id+'  /  Design',id==='V2'?'Curve the pads to fit the sphere.':'Keep the curve. Add textured pads.')
 if(simOn&&x>=map(simulate)&&x<map(balanceAt))return cue(id+'  /  Simulation',id==='V2'?'Grip the dry sphere at 0.25 N per pad.':'Test the new pads on a slick sphere.')
 if(simOn&&x>=map(balanceAt)&&x<map(testLift))return cue(id+'  /  Force','Can friction support 24 g?')
 if(simOn&&x>=map(testLift)&&x<map(fab))return cue(id+'  /  Test lift','Lift and check for slip.')
 }
 if(x>=scan&&x<match&&inputs.RGB&&inputs.Depth)cue('Perception','Combine color and depth.')
 else if(x>=weigh&&x<predict&&inputs.Scale)cue('Mass','Of the two spheres, choose the lighter one.')
 else if(x>=predict&&x<attempt)cue('Prediction','The shape fits. Will the grip hold?')
 else if(x>=attempt&&x<slip)cue('First lift','Can flat pads hold the sphere?')
 else if(x>=slip&&x<withdraw+.55)cue('First lift','The sphere slips onto the scale.')
 else if(x>=learn&&x<measure)cue('Hypothesis 01','Was the grip off-center?')
 else if(x>=measure&&x<slip+delay)cue('Test 01  /  Position','Recenter and lift at the same force.')
 else if(x>=slip+delay&&x<consider)cue('Test 01  /  Result','Even a centered grip slips.')
 else if(x>=consider&&x<touch)cue('Test 02  /  Force','Would a stronger grip prevent slip?')
 else if(x>=touch&&x<lower&&inputs.Touch)cue('Test 02  /  Force','Check pressure at 0.50 N per pad.')
 else if(x>=lower&&x<conclusion&&inputs.Touch)cue('Test 02  /  Release','Set it down and inspect the pads.')
 else if(x>=conclusion&&x<update&&inputs.Touch)cue('Evidence','More force stops slip but raises pressure.')
 else if(x>=update&&x<study&&inputs.Touch)cue('Memory','Save both trials for comparison.')
 else if(x>=study&&x<proposal&&inputs.Touch)cue('Contact','Where is the load concentrated?')
 else if(x>=proposal&&x<evolve&&inputs.Touch)cue('Hypothesis','Could curved pads spread the load?')
 else if(x>=evolve&&x<arrive)cue('V2  /  Design goal','Take the contact map to CAD.')
 else if(x>=leave&&x<rackAt)cue('Tool change','Move to the tool rack.')
 else if(x>=inspectReal&&x<contrastAt&&slick&&physical)cue('V2  /  Slip','Inspect the pads after the slip.')
 else if(x>=redesign&&x<at3(arrive))cue('V3  /  Redesign','Can a new lining prevent slip?')
 else if(x>=fab&&x<controlsAt)cue('V2  /  Fabrication',simOn?'The dry test passed. Print the curved pads.':'Print the untested curved pads.')
 else if(x>=controlsAt&&x<buildAt)cue('V2  /  Printer','Start the printer and raise the bed.')
 else if(x>=buildAt&&x<built)cue('V2  /  Time-lapse','Build the two curved pads together.')
 else if(x>=built&&x<fitAt)cue('V2  /  Transfer','Carry both pads to the drive.')
 
 
 else if(x>=at3(fab)&&x<at3(start))cue('V3  /  Fabrication','Print the new lining on the same curved profile.')
 else if(x>=at3(start)&&x<at3(built))cue('V3  /  Time-lapse','Build the carrier and textured lining.')
 else if(x>=at3(built)&&x<parkV2)cue('V3  /  Tool station','Return V2 to the rack for a pad change.')
 else if(x>=parkV2&&x<parked+2.73)cue('V3  /  Reuse the drive','Park V2 and release the wrist.')
 else if(x>=unloadV2&&x<sendV3)cue('V3  /  Remove pads','Move the old pads to storage.')
 else if(x>=sendV3&&x<pickV3)cue('V3  /  Install pads','Align the textured pads and lock them in.')
 else if(x>=pickV3&&x<secure)cue('V3  /  Reconnect','Return to the rack and align the wrist.')
 else if(x>=secure&&x<test3(returnAt))cue('V3  /  Tool check','Lock the wrist and test the jaw travel.')
 else if(x>=swing&&x<approachSeat)cue('V3  /  Carry','Keep the grip steady on the way to the seat.')
}

seek.oninput=()=>{chosenArea=null;focusTrial=-1;pause(true);show(+seek.value>=+seek.max-.01?end:storyMode?sourceTime(+seek.value):+seek.value)}
speed.onclick=()=>{rate=rate===1?.5:rate===.5?1.5:1;speed.textContent=rate+'×';window.inlineStatus?.()}
let lostGPU=false
window.labAnimating=()=>!paused&&!document.hidden&&!lostGPU
function resumeFrame(){
 last=viewStamp=performance.now()
 if(!document.hidden&&!lostGPU){scheduleView();wakePlayback()}
}
document.addEventListener('visibilitychange',resumeFrame)
window.addEventListener('pageshow',resumeFrame)
C.addEventListener('webglcontextlost',event=>{event.preventDefault();lostGPU=true;viewStamp=0})
C.addEventListener('webglcontextrestored',()=>{lostGPU=false
 if(exterior.complete&&exterior.naturalWidth)exterior.onload()
 resumeFrame()})
// Prepare the point, wireframe and transparent shaders before the scan.
function warmPerception(){
 if(lostGPU||document.hidden)return
 R.compileAsync(fx,cam,S).catch(error=>console.warn('Shader warm-up skipped',error))
}
if(window.requestIdleCallback)requestIdleCallback(warmPerception,{timeout:1500})
else setTimeout(warmPerception,550)
var frameHandle
function wakePlayback(){
 if(!frameHandle&&window.labAnimating?.())frameHandle=requestAnimationFrame(tick)
}
function tick(now){
 frameHandle=0
 if(window.labAnimating()){
 playingStep=true
 try{const dt=Math.max(0,Math.min(.055,(now-last)/1000))*rate;if(!window.previewStep?.(dt))show(storyMode?sourceTime(shortTime(t)+dt):t+dt)}finally{playingStep=false}
 }
 last=now;wakePlayback()
}
$('jump').onclick=()=>{jumpCamera();pause(false);show(attempt)}
$('forceJump').onclick=()=>{jumpCamera();pause(false);show(forceStart-1.3)}
function v3Frame(x,t){
 journal.hidden=true
 function say(label,line,data,note){
 describe('V3  /  '+label,observer&&note?note:line,'third'+label+line+data,'<div class="gapInfo">'+data+'</div>')
 }
 if(x<at3(simulate)){
 const i=[depart,arrive,run+.85,profileAt,curveAt,curveAt+1.65,assembled,assembled+1.8].filter(v=>t>=v).length
 const lines=['Can a new lining hold at the same force?','Keep the curve. Redesign the contact surface.','Load the V2 slip replay and friction tests.','At μ 0.30, V2 cannot support 24 g.','Keep the curve and test a grippier lining.','Add textured lining.','Mirror the tread on the second pad.','Check the same mounting points.','Test the new material before printing.']
 const data=['V2 · Slick → V3 · New lining','R 20 mm · 0.25 N per pad','Test case · μ 0.30','Friction 0.150 N < 0.235 N','R 20 mm · Same force','Target μ 0.65','Two lined pads','Drive retained','V3 · μ 0.65 target']
 say(['Redesign','Workstation','Load evidence','Slip analysis','Keep geometry','Add tread','Pair pads','Check fit','Draft ready'][i],lines[i],data[i]+(i>2?' <button id="blueprint">View CAD</button>':''),i===0?'Test a new lining at the same 0.25 N per pad.':i===4?'Holding 24 g needs μ above 0.47.':null)
 }else if(x<at3(fab))return
 else if(x<at3(start))say('Fabrication',t<toPrinter?'Send both inserts to the printer.':t<controlsAt?'Move to the printer with V2.':'Start the new print job.',simOn?'Slick simulation ✓':'Simulation skipped')
 else if(x<at3(built)){
 const n=Math.max(0,Math.ceil(40*(t-buildAt)/(built-buildAt)))
 say('Print inserts',t<buildAt?'Raise the print bed.':'Print the carrier and flexible tread.','Layer '+n+' / 40 <progress max="40" value="'+n+'"></progress>')
 }else if(x<queue)say('Print complete','Park the nozzle and raise the tray.','40 / 40 · Both pads ready')
 else if(x<parkV2)say('Tool station','Return V2 before sending the new pair.','V3 · Waiting on tray')
 else if(x<parked)say('Park V2',x<unbolt?'Seat the drive on the rack.':'Unlock the drive.','Rack B · V2')
 else if(x<parked+2.73)say('Undock','Lift the wrist clear of the drive.','V2 · Supported')
 else if(x<unloadV2)say('Clear rails','Back away from the transfer rails.','Drive supported')
 else if(x<offV2)say('Remove V2','Support the old pads before release.','Drive stays on rack B')
 else if(x<sendV3)say('Clear tray','Move the smooth pads to storage.','V2 · Removed')
 else if(x<pickV3)say('Install V3',t<across?'Send the lined pads to the rack.':t<fitAt?'Align both pads below the drive.':t<latched?'Lift into the sockets.':'Lock both pads and lower the tray.','Same drive · New inserts')
 else if(x<secure-2.71)say('Return to rack','Return through the clear aisle.','V3 · Ready to attach')
 else if(x<test3(returnAt))say('Tool check',x<secure?'Align the wrist.':t<take?'Lock the wrist.':t<cycle?'Lift clear of the supports.':'Check jaw travel with no load.','V3 · Textured pads')
 else if(x<test3(station))say('Return','Repeat the lift on the same sphere.','V3 · Physical trial pending')
 else if(!physical)say('Test paused','Enable Physical test to try V3.','24 g · Waiting')
 else if(x<trial)say('Physical test',t<squeezeAt?'Center the lined pads.':'Apply the same force as V2.',(slick?'Slick':'Dry')+' · 24 g · 0.25 N per pad')
 else if(x<down3){
 const up=x<trial+2.65,back=x>=lower3,phase=up?'Lift':back?'Lower':'Hold'
 const delta=Math.abs(ball.position.y-(v2.position.y-.592))*20/.35
 say(phase,up?'Lift slowly. Watch the contact.':back?'Lower the sphere onto the scale.':'The sphere stays between the pads.',
 (slick?'Slick':'Dry')+' · '+(up?'↑ ':back?'↓ ':'')+(height3(x)*20/.35).toFixed(1)+' mm'+(!up&&!back?' · Slip '+delta.toFixed(1)+' mm':''),
 up?'Monitor displacement relative to the pads.':back?'Keep both contacts until the scale supports the load.':'No relative motion during the hold.')
 }
 else if(x<down3+3.8)say('Release','Open the jaws after the scale takes the load.','Scale · 24 g')
 else say('Result',slick?'V3 held the slick sphere at the same force.':'V3 held on dry. Try the slick surface.',(slick?'<b class="badCase">V2 slipped</b> ':'<button id="other">Try slick</button> ')+'<b class="goodCase">V3 held</b> <button id="redo3">Replay V3</button>','One successful lift on this surface.')
}
$('evidence').addEventListener('click',e=>{if(e.target.id==='redo3'){fadeTrial();pause(false);show(redesign)}})

window.act={shortTime,sourceTime,storyLength,pacing,carry,swing,transport,approachSeat,descend,easeOut,clearSeat,verifySeat,logAt,saved,seat,controlledGap,redesign,queue,parkV2,parked,unloadV2,offV2,sendV3,pickV3,secure,trial,lower3,down3,at3,test3,retired,tray2,returnAt,crossRoom,station,probeAt,squeezeAt,contactAt,realLift,loseAt,touchDown,stableAt,inspectReal,setBack,releaseReal,contrastAt,hypothesis,sweepAt,inference,partRise,realGap,layers,rails,sleeves,liftJack,v2,inserts,pallet,tip,bed,button,fab,toPrinter,controlsAt,start,buildAt,built,ship,across,fitAt,latched,leave,rackAt,releaseAt,drop,lockAt,take,cycle,simulate,clampAt,preloadAt,balanceAt,testLift,heldAt,modelAt,evolve,depart,arrive,run,profileAt,curveAt,assembled,study,spread,proposal,review,compareForce,update,retrieve,recordsAt,forceStart,touch,ramp,raise,check,lower,supported,unload,open,inspect,conclusion,loadAt,centerEstimate,show,scan,match,weigh,predict,end,inputs,auto,clouds,learn,recall,measure,align,correct,centered,retry,delay,compare,consider}
$('learnJump').onclick=()=>{jumpCamera();pause(false);show(learn-.48)}
let resumeSheet=false
const cadSheet=$('sheetCAD')
cadSheet.setAttribute('aria-labelledby','cadTitle')
cadSheet.innerHTML='<div id="cadBar"><strong id="cadTitle"></strong><button id="cadZoom" aria-pressed="false">2×</button><button id="cadClose">Close ×</button></div><div id="cadPan" tabindex="0" aria-label="CAD drawing"></div><div id="cadReadout"></div>'
const cadStyle=document.createElement('style')
cadStyle.textContent=`
#sheetCAD{width:min(94vw,920px);max-height:94dvh;color:#ebf6ff;overflow:auto;font:14px/1.4 var(--prose-font)}
#sheetCAD #cadBar{position:sticky;top:0;background:#102740;display:flex;align-items:center;gap:8px;padding:8px 12px;z-index:1}
#cadTitle{margin-right:auto;font-size:16px}
#sheetCAD button{float:none;background:#274865;color:white;min-height:40px;min-width:44px;padding:8px 12px;font-size:14px}
#sheetCAD #cadZoom[aria-pressed=true]{background:#93f2de;color:#12334a}
#cadPan{overflow:auto;max-height:56dvh;overscroll-behavior:contain;touch-action:pan-x pan-y pinch-zoom}
#sheetCAD #cadPan canvas{width:100%;max-width:none;height:auto;pointer-events:none}
#sheetCAD #cadPan.zoomed canvas{width:200%}
#cadReadout{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1px;background:#32516b}
#cadReadout div{background:#173550;padding:10px 14px;color:#c2d9ef;font-size:13px}
#cadReadout b{display:block;color:#91f1dd;font-size:16px;font-variant-numeric:tabular-nums}
#evidence #blueprint{min-height:32px;white-space:nowrap;flex-shrink:0}
@media(max-width:540px){#evidence .simData{min-width:0;max-width:96vw;gap:5px;justify-content:center}#evidence .simData .compareLoads{min-width:0;max-width:calc(96vw - 80px)}#evidence #blueprint{font-size:11px;padding:6px 8px}}
@media (orientation:landscape) and (max-height:520px) and (min-width:480px){
 #sheetCAD[open]{display:grid;grid-template-columns:minmax(0,1fr) clamp(160px,25vw,240px);grid-template-rows:auto minmax(0,1fr);height:94dvh;overflow:hidden}
 #cadBar{grid-column:1/-1}
 #cadPan{min-width:0;min-height:0;max-height:none;display:flex;flex-direction:column;container-type:size}
 #sheetCAD #cadPan canvas{flex:none;margin:auto;width:min(100%,156.65cqh)}
 #sheetCAD #cadPan.zoomed canvas{width:min(200%,313.3cqh)}
 #cadReadout{grid-template-columns:1fr;grid-template-rows:repeat(4,1fr);min-height:0;overflow:auto}
 #cadReadout div{display:flex;flex-direction:column;justify-content:center;padding:3px 12px;line-height:1.22}
 #cadReadout b{font-size:15px}
}
`
document.head.appendChild(cadStyle)
function cadZoom(on){
 const pan=$('cadPan')
 pan.classList.toggle('zoomed',on)
 $('cadZoom').setAttribute('aria-pressed',String(on))
 $('cadZoom').textContent=on?'Fit':'2×'
 pan.scrollLeft=on?(pan.scrollWidth-pan.clientWidth)*.28:0
 pan.scrollTop=on?(pan.scrollHeight-pan.clientHeight)/2:0
}
$('cadZoom').onclick=()=>cadZoom(!$('cadPan').classList.contains('zoomed'))
$('cadClose').onclick=()=>cadSheet.close()
$('evidence').addEventListener('click',e=>{
 if(e.target.id!=='blueprint'||cadSheet.open)return
 resumeSheet=!paused&&t<end;pause(true);show(t)
 const x=sceneTime(t),sim=x>=simulate&&x<fab,raw=x<curveAt
 const m=modelAt(x)
 $('cadTitle').textContent=(third?'V3':'V2')+(sim?' · Simulation':' · CAD')
 const rows=sim?[
  ['Force per pad',m.f.toFixed(2)+' N'],['Friction limit',m.cap.toFixed(3)+' N'],
  ['Weight',m.weight.toFixed(3)+' N'],[third?'Target μ':'Dry μ',third?'0.65':'0.60']
 ]:[
  ['Sphere diameter','40 mm'],['Pad radius',!third&&raw?'Flat':'20 mm'],
  third?[raw?'V2 μ estimate':'V3 μ target',raw?'0.30':'0.65']:[raw?'Baseline area':'Target area',raw?'10 mm²':'25 mm²'],
  ['Force per pad','0.25 N']
 ]
 $('cadReadout').innerHTML=rows.map(([label,value])=>'<div>'+label+'<b>'+value+'</b></div>').join('')
 $('cadPan').appendChild(board.canvas)
 cadSheet.showModal();cadSheet.scrollTop=0;cadZoom(false)
})
cadSheet.onclick=e=>{if(e.target===cadSheet)cadSheet.close()}
cadSheet.onclose=()=>{if(resumeSheet)pause(false);resumeSheet=false}

$('designJump').onclick=()=>{jumpCamera();pause(false);show(evolve-2)}
pause(paused);show(location.hash==='#failure'?attempt-2:location.hash==='#redesign'?retrieve-.7:location.hash==='#friction'?realLift-2:location.hash==='#study'?retrieve:location.hash==='#memory'?review-1.2:location.hash==='#force'?forceStart-1.3:location.hash==='#learn'?learn-.48:location.hash==='#grasp'?attempt-1:0);wakePlayback()
// Only persist experiment settings and camera choices. The receiving tab
// reconstructs the scene from source time, independent of the viewport.
function sessionState(){
 return {
  v:1,preset,orbitX,orbitY,zoom:zoomGoal,lock:preset===8?viewList[8]:undefined,
  observer,inputs,stored,simOn,physical,slick,third,liveFit,freshStudy,
  stayPaused,resumeSim,lessons:[...lessonLog],focusTrial,chosenArea,
  scenes:trayRow.classList.contains('scenes')
 }
}
function applySession(raw){
 if(!raw||raw.length>3000)return
 let s
 try{s=JSON.parse(raw)}catch{return}
 if(s?.v!==1)return
 const flag=(key,initial)=>typeof s[key]==='boolean'?s[key]:initial
 const num=(n,min,max,initial)=>Number.isFinite(n)&&n>=min&&n<=max?n:initial
 for(const name of Object.keys(inputs)){
  if(typeof s.inputs?.[name]==='boolean')inputs[name]=s.inputs[name]
 }
 stored=flag('stored',true);simOn=flag('simOn',true);physical=flag('physical',true)
 slick=flag('slick',true);observer=flag('observer',false)
 freshStudy=flag('freshStudy',false);third=flag('third',false)
 resumeSim=flag('resumeSim',true);stayPaused=flag('stayPaused',false)
 liveFit=flag('liveFit',null)
 focusTrial=[1,2,3].includes(s.focusTrial)?s.focusTrial:-1
 chosenArea=[10,25].includes(s.chosenArea)?s.chosenArea:null
 lessonLog.clear()
 if(Array.isArray(s.lessons))for(const item of s.lessons)if(item==='Dry'||item==='Slick')lessonLog.add(item)
 const flags=[...Object.values(inputs),stored,simOn,physical,slick,!slick,observer,!observer]
 ;[...gates,$('slick'),$('dry'),$('observer'),$('robot')].forEach((el,i)=>el.setAttribute('aria-pressed',flags[i]))
 chooseTray(flag('scenes',false))
 preset=Number.isInteger(s.preset)?num(s.preset,0,8,0):0
 if(preset===8){
  if(Array.isArray(s.lock)&&s.lock.length===6&&s.lock.every(x=>Number.isFinite(x)&&Math.abs(x)<=100)&&s.lock[2]>.01)viewList[8]=s.lock
  else preset=0
 }
 manual=preset!==0;viewFlight=null;trackingOffset=null
 orbitX=num(s.orbitX,-7,7,0);orbitY=num(s.orbitY,-4,4,0)
 k=zoomGoal=num(s.zoom,.65,3,1)
 indicate()
}

if(window===window.top){
 document.documentElement.classList.remove('inlineLab')
 const params=new URLSearchParams(location.hash.slice(1))
 storyMode=params.get('mode')!=='Explore'
 const speedValue=Number(params.get('rate'))
 rate=[.5,1,1.5].includes(speedValue)?speedValue:1
 speed.textContent=rate+'×'
 applySession(params.get('session'))
 onresize();pause(params.get('paused')==='true'||(!params.has('paused')&&reduced.matches))
 const start=Number(params.get('time'))
 t=Number.isFinite(start)?Math.max(0,Math.min(end,start)):0
 show(t)
}else {
 let inspecting=false,storedView=null,lastMode=''
 function finishOrbit(){
  if(!inspecting)return
  inspecting=false;pts.clear();auto()
 }
 function saveView(){return {orbitX,orbitY,k,inspecting,paused}}
 function restoreView(v){
  homeCamera();orbitX=v.orbitX;orbitY=v.orbitY;zoomGoal=k=v.k;indicate()
 }
 let savedLessons=[],savedFit=null
 let inline=true,manualStop=reduced.matches,wasVisible=false,bookmark=0,lastPost=''
 const announce=payload=>parent.postMessage({kind:'lab',...payload},'*')
// Each shot has a local time axis. Source times always refer to the original pose sequence.
const reel=[
 [0,2.85,[[0.0,0],[0.72,4],[0.94,5],[1.45,6.68],[1.96,8.93],[2.48,10.61],[2.85,scan]],'Find a part that fits without damage.'],
 [0,1.6,[[0.0,scan],[1.6,match]],'Compare shape and color.'],
 [0,1.65,[[0.0,match],[0.61875,weigh],[1.65,predict]],'Choose the lighter sphere.'],
 [0,1.55,[[0.0,predict],[1.55,attempt]],'The 24 g sphere fits.'],
 [0,3.5,[[0.0,attempt],[0.793333,closing],[1.236667,lift],[1.983333,slip],[3.5,withdraw+.3]],'V1  ·  The sphere slips from the flat pads.'],
 [1,2.9,[[0.0,retry-.33],[1.6675,slip+delay],[2.9,settled+delay+.27]],'Even a centered grip slips.'],
 [1,3.1,[[0.0,touch-.16],[1.799216,raise],[3.1,lower+.22]],'More force raises contact pressure.'],
 [1,3.6,[[0.0,study+.56],[0.763636,proposal],[1.254545,depart],[1.745455,depart+1.77],[2.890909,depart+4.52],[3.6,arrive]],'Can wider pads spread the same force?'],
 [2,2.7,[[0.0,arrive],[1.08,profileAt],[2.7,assembled+.8]],'V2  ·  Curve the pads for more contact.'],
 [2,2.2,[[0.0,testLift-.85],[1.05,heldAt],[1.34,toPrinter],[1.53,toPrinter+.94],[2.12,toPrinter+2.62],[2.2,toPrinter+3.0]],'In simulation, V2 holds on a dry surface.'],
 [2,2.65,[[0.0,toPrinter+3.0],[1.06,controlsAt],[1.6,buildAt],[2.4,built],[2.65,built+1.25]],'Print the curved pads for V2.'],
 [2,2.05,[[0.0,built+1.25],[0.42,across],[0.67,leave],[1.77,rackAt],[2.05,releaseAt-.15]],'Bring the pads to the rack and dock V1.'],
 [2,3.25,[[0.0,releaseAt-.15],[0.51,drop],[1.6,lockAt],[2.13,take],[3.25,take+1.28]],'Release V1 and lock V2 onto the wrist.'],
 [2,3.6,[[0.0,take+1.28],[.32,returnAt],[.65,crossRoom-1.68],[1.21,crossRoom],[2.25,crossRoom+5.98],[2.81,crossRoom+7.66],[2.96,station],[3.6,squeezeAt+.2]],'Check the jaws and return to the scale.'],
 [2,2.95,[[0.0,squeezeAt+.2],[0.58,realLift],[1.35,loseAt],[2.65,stableAt+.35],[2.95,stableAt+1.22]],'V2 slips on the real surface. Why?'],
 [2,3.25,[[0.0,sweepAt+2*caseTime-.22],[0.577778,inference],[1.011111,at3(depart)],[1.468519,at3(depart+1.77)],[2.612037,at3(depart+4.52)],[3.25,at3(arrive)]],'Lower friction recreates the slip in simulation.'],
 [2,2.25,[[0,at3(arrive)],[.43,at3(run)],[.75,at3(run+2)],[1.11,at3(run+3.95)],[1.25,at3(profileAt)],[2.04,at3(assembled)],[2.25,depart3]],'V3  ·  Add texture for grip.'],
 [2,2.2,[[0,depart3],[.85,at3(buildAt)],[1.58,at3(built)],[1.78,at3(built+1.35)],[2.2,parkV2]],'Print the textured pads and return to the rack.'],
 [2,2.5,[[0,parkV2],[.61625,unbolt],[.85,parked],[1.16625,offV2],[1.44125,sendV3],[1.77125,pickV3],[1.9775,dock3],[2.225,secure],[2.5,test3(take)]],'Replace the smooth pads and lock V3.'],
 [2,4.2,[[0,test3(take)],[.79,test3(returnAt)],[1.12,test3(returnAt+1.55)],[1.34,test3(crossRoom-1.68)],[1.86,test3(crossRoom)],[3.06,test3(crossRoom+5.98)],[3.55,test3(crossRoom+7.66)],[3.75,test3(station)],[4.2,trial-.8]],'Bring V3 back to the sphere.'],
 [2,2.2,[[0.0,trial-.8],[0.4,trial],[1.25,trial+2.65],[1.55,carry],[2.2,swing]],'V3 holds at the original grip force.'],
 [2,1.85,[[0.0,swing],[0.91,transport],[1.85,steer]],'Carry the sphere to the seat.'],
 [2,4.2,[[0.0,steer],[0.85,steer+2.68],[1.38,approachSeat],[1.99,descend],[3.04,easeOut],[3.64,down3],[4.2,clearSeat+.28]],'Align, lower and gently release.'],
 [2,3.2,[[0.0,clearSeat+.28],[1.55,verifySeat],[3.2,verifySeat+1.18]],'Assembly complete. Save the grip for reuse.']
]
let previewTime=0,total=0,shotIndex=0
const starts=[]
for(const [chapter,duration,keys] of reel){
 if(starts[chapter]===undefined)starts[chapter]=total
 const slopes=keys.slice(1).map(([x,y],i)=>(y-keys[i][1])/(x-keys[i][0]))
 keys.forEach((key,i)=>key.push(i===0?slopes[0]:i===slopes.length?slopes.at(-1):2/(1/slopes[i-1]+1/slopes[i])))
 total=Math.round((total+duration)*100)/100
}
starts.push(total)
function sourceAt(keys,u){
 for(let i=1;i<keys.length;i++){
  const [x,y,m]=keys[i-1],[x1,y1,m1]=keys[i]
  if(u>x1)continue
  const d=x1-x,f=(u-x)/d
  // The chassis already eases to zero at these stops. Avoid double easing.
  if((keys===reel[13][2]&&i>=3&&i<=6)||(keys===reel[19][2]&&i>=3&&i<=7))return y+(y1-y)*f
  return y+(y1-y)*f*f*(3-2*f)+d*f*(1-f)*(m*(1-f)-m1*f)
 }
 return keys.at(-1)[1]
}
// One live view, evaluated from absolute time for playback and seeking.
function focusWindow(t,start,inEnd,outStart,end){
 const ramp=x=>{x=Math.max(0,Math.min(1,x));return x*x*(3-2*x)}
 return ramp((t-start)/(inEnd-start))*(1-ramp((t-outStart)/(end-outStart)))
}
window.previewFraming=()=>{
 if(!inline)return false
 const wide=smooth(C.clientWidth/C.clientHeight,1.35,2)
 const fit=(p,l)=>p+(l-p)*wide
 const room=labOverview()
 const cad=focusWindow(previewTime+4.95-3.2,20.35,23.05,26.38,28.78)
          +focusWindow(previewTime-1-3.75,36.38,39.13,40.25,42.55)
 const seat=focusWindow(previewTime-5-7,44.05,48.35,49.55,52.50)
 const next=seat>0?[.32,2.45,3.65,.22,.435,fit(5.85,7.85)]:cadView(fit)
 const u=cad+seat
 // Logarithmic scale keeps relative zoom speed balanced.
 const pose=room.map((v,i)=>i===5?v*Math.pow(next[i]/v,u):v+(next[i]-v)*u)
 target.set(...pose.slice(0,3));a=pose[3];b=pose[4];extent=pose[5]
 return true
}
function selectTime(seconds){
 previewTime=Math.min(total,Math.max(0,seconds))
 let i=0,u=previewTime
 while(i<reel.length-1&&u>=reel[i][1]-1e-8){u-=reel[i][1];i++}
 shotIndex=i
 window.armJoin=inline&&[5,6,7,15].includes(i)&&u<.28?[reel[i-1][2].at(-1)[1],Math.max(0,u)]:null
 if(previewTime>=total)pause(true)
 show(sourceAt(reel[i][2],Math.max(0,u)))
}
window.previewStep=dt=>{
 if(!inline)return false
 selectTime(previewTime+dt)
 return true
}
window.previewClock=()=>inline?previewTime:-1
window.previewActive=()=>inline

 function report(){
  if(!inline){
   const mode=storyMode?'Story':'Explore'
   const session=JSON.stringify(sessionState())
   const key=[mode,Math.floor(t*20),paused,rate,session].join('|')
   if(key!==lastMode){lastMode=key;announce({mode,time:t,paused,rate,session})}
   return
  }
  const [act,,,caption]=reel[shotIndex],playing=!paused,ended=previewTime>=total
  const progress=Math.round(100*(previewTime-starts[act])/(starts[act+1]-starts[act]))
  const seconds=ended?Math.round(total):Math.floor(previewTime)
  const key=[act,caption,playing,ended,progress,seconds,Math.floor(previewTime*10)].join('|')
  if(key===lastPost)return
  lastPost=key;announce({time:previewTime,caption,act,playing,ended,progress,seconds,length:Math.round(total)})
 }
 window.inlineStatus=report
 window.cameraChanged=()=>{if(!inline)report()}
 // Click-only settings must also publish when playback is paused.
 document.addEventListener('click',()=>{if(!inline)report()})
 function homeCamera(){
  auto();viewFlight=null;trackingOffset=null
 }
 function enterStory(x,run){
  chosenArea=null;focusTrial=-1;historyKey=''
  pause(!run);show(x);report()
 }
 function sync(){
  if(!inline)return
  if(previewTime<total)pause(!wasVisible||manualStop||inspecting)
  report()
 }
 window.addEventListener('message',({source,data:m})=>{
  if(source!==parent||m?.kind!=='lab-host')return
  if(m.cmd==='detach'&&!inline){pause(true);report()}
  if(m.cmd==='visibility'){wasVisible=m.arg;sync()}
  if(m.cmd==='observe'&&inline){
   if(m.arg){inspecting=true;pause(true);report()}
   else{finishOrbit();sync()}
  }
  if(m.cmd==='seek'&&inline&&Number.isFinite(m.arg)){
   finishOrbit();manualStop=true;homeCamera();pause(true);selectTime(m.arg>=total-.001?total:m.arg)
  }
  if(m.cmd==='chapter'&&inline){
   finishOrbit()
   manualStop=false;const x=starts[m.arg]
   if(!Number.isFinite(x))return
   homeCamera();pause(false);selectTime(x)
  }
  if(m.cmd==='toggle'&&inline){
   finishOrbit();manualStop=!paused
   if(previewTime>=total){manualStop=false;homeCamera();pause(false);selectTime(0)}else{pause(manualStop);report()}
  }
  if(m.cmd==='expand'&&inline){
   storedView=saveView();lastMode="";inspecting=false;pts.clear();bookmark=t;savedLessons=[...lessonLog];savedFit=liveFit;inline=false;document.documentElement.classList.remove('inlineLab')
   if(m.arg==='current')restoreView(storedView);else homeCamera()
   storyMode=m.arg!=='explore'
   onresize();enterStory(m.arg==='current'||m.arg==='continue'?bookmark:0,m.arg==='current'?!storedView.paused:true)
  }
  if(m.cmd==='close'&&!inline){
   if($('sheetCAD').open){resumeSheet=false;$('sheetCAD').close()}
   nav.classList.remove('open')
   // Restore the inline session in one pass, without replaying each switch handler.
   for(const name of Object.keys(inputs))inputs[name]=true
   stored=simOn=physical=slick=resumeSim=true
   observer=freshStudy=stayPaused=third=false;chosenArea=null;focusTrial=-1;historyKey=''
   for(const el of [...gates,$('slick'),$('robot')])el.setAttribute('aria-pressed','true')
   for(const id of ['dry','observer'])$(id).setAttribute('aria-pressed','false')
   lessonLog.clear();savedLessons.forEach(v=>lessonLog.add(v))
   info='';priorBadge='';lastDock='';lastBlock=''
   lastTrialImage?.remove()
   rate=1;speed.textContent='1×';storyMode=true;chooseTray(false);pts.clear();inspecting=storedView.inspecting;restoreView(storedView)
   document.documentElement.classList.add('inlineLab')
   wasVisible=m.arg;inline=true;lastPost='';onresize();pause(!wasVisible||manualStop||inspecting||previewTime>=total);selectTime(previewTime,true);liveFit=savedFit
  }
 })
 document.addEventListener('keydown',e=>{
  if(e.key==='Escape'&&inline&&inspecting)announce({exitOrbit:true})
  if(e.key==='Escape'&&!inline&&!$('sheetCAD').open&&!nav.classList.contains('open'))announce({close:true})
 },true)
 report();announce({ready:true})
}
// Compact playback applies only to the full player on landscape phones.
{
 const root=document.documentElement
 const landscape=matchMedia('(orientation:landscape) and (max-height:520px) and (max-width:1024px)')
 const held=new Set()
 let timer=0, tap=null
 const reveal=document.createElement('button')
 reveal.id='showTools';reveal.textContent='Show controls'
 reveal.setAttribute('aria-controls','row paceBar')
 document.body.append(reveal)
 const enabled=()=>landscape.matches&&!root.classList.contains('inlineLab')
 function setQuiet(value){
  if(root.classList.contains('watching')===value)return
  root.classList.toggle('watching',value)
  if(!document.hidden)onresize()
 }
 function idle(){
  clearTimeout(timer)
  if(!enabled()||paused||document.hidden)return
  timer=setTimeout(()=>{
   if(!enabled()||paused||document.hidden)return
   if(held.size||nav.classList.contains('open')||$('sheetCAD').open||
      document.querySelector('#foot :focus-visible,#bar :focus-visible'))return idle()
   setQuiet(true)
  },3200)
 }
 function wake(){
  setQuiet(false);idle()
 }
 window.mobilePlayback=()=>queueMicrotask(wake)
 reveal.onclick=wake
 document.addEventListener('keydown',wake,true)
 document.addEventListener('pointerdown',e=>{
  if(!enabled())return
  held.add(e.pointerId);clearTimeout(timer)
  tap=held.size===1&&e.target===C?[e.clientX,e.clientY]:null
 },true)
 function release(e){
  if(!held.delete(e.pointerId))return
  if(e.type==='pointerup'&&tap&&Math.hypot(e.clientX-tap[0],e.clientY-tap[1])<8)wake()
  else idle()
  tap=null
 }
 document.addEventListener('pointerup',release,true)
 document.addEventListener('pointercancel',release,true)
 function reset(){held.clear();tap=null;wake()}
 window.addEventListener('blur',reset)
 window.addEventListener('resize',reset)
 document.addEventListener('visibilitychange',reset)
 new MutationObserver(records=>{if(records.some(r=>r.oldValue?.includes('inlineLab')!==root.classList.contains('inlineLab')))reset()}).observe(root,{attributeFilter:['class'],attributes:true,attributeOldValue:true})
 idle()
}
})()
