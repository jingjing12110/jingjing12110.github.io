(()=>{
 const root=document.getElementById('researchLab'),get=id=>document.getElementById('lab'+id),stage=get('Stage'),play=get('Play'),chapters=[...get('Chapters').children]
 let frame=get('Frame')
 let open=false,visible=false,ready=false,trigger,position,active=false,offset,originalWidth,originalHeight
 const send=(cmd,arg)=>frame.contentWindow.postMessage({kind:'lab-host',cmd,arg},'*')
 const orbit=get('Orbit'),seek=get('Seek')
 let inspecting=false,dragging=false,line='',storedOrbit=false
 const stamp=n=>Math.floor(n/60)+':'+String(Math.floor(n)%60).padStart(2,'0')
 const caption=()=>{const txt=inspecting?(matchMedia('(pointer:coarse)').matches?'Drag to rotate · Pinch to zoom':'Drag to rotate · Scroll to zoom'):line
  if(get('Caption').textContent!==txt)get('Caption').textContent=txt}
 function displayOrbit(on){
  inspecting=on;root.classList.toggle('inspect',on)
  orbit.setAttribute('aria-pressed',on)
  orbit.querySelector('span').textContent=on?'Done':'3D'
  orbit.title=on?'Return to the automatic camera':'Pause and inspect this moment in 3D'
  caption()
 }
 function observe(on){
  if(!ready||open||inspecting===on)return
  displayOrbit(on);send('observe',on)
 }
 orbit.onclick=()=>observe(!inspecting)
 document.addEventListener('pointerdown',e=>{if(!root.contains(e.target))observe(false)},true)
 document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!open)observe(false)})
 function progress(x){
  seek.style.setProperty('--progress',100*x/Number(seek.max)+'%')
  seek.setAttribute('aria-valuetext',stamp(Math.round(x))+' of 1:06')
 }
 seek.onpointerdown=()=>{dragging=true}
 seek.onpointerup=seek.onpointercancel=seek.onchange=seek.onblur=()=>{dragging=false}
 seek.oninput=()=>{
  displayOrbit(false);progress(+seek.value)
  send('seek',+seek.value)
 }
 const start=get('Start'), notice=get('Notice'), movie=get('Movie'), alt=get('Alt'), label=get('Caption')
 const controls=[get('Dock'),get('Track')]
 controls.forEach(el=>el.inert=true)
 const original=label.textContent
 const cues=[[2.85, "Find a part that fits without damage."], [4.45, "Compare shape and color."], [6.1, "Choose the lighter sphere."], [7.65, "The 24 g sphere fits."], [11.15, "V1  ·  The sphere slips from the flat pads."], [14.05, "Even a centered grip slips."], [17.15, "More force raises contact pressure."], [20.75, "Can wider pads spread the same force?"], [23.45, "V2  ·  Curve the pads for more contact."], [25.65, "In simulation, V2 holds on a dry surface."], [28.3, "Print the curved pads for V2."], [30.35, "Bring the pads to the rack and dock V1."], [33.6, "Release V1 and lock V2 onto the wrist."], [37.2, "Check the jaws and return to the scale."], [40.15, "V2 slips on the real surface. Why?"], [43.4, "Lower friction recreates the slip in simulation."], [45.65, "V3  ·  Add texture for grip."], [47.85, "Print the textured pads and return to the rack."], [50.35, "Replace the smooth pads and lock V3."], [54.55, "Bring V3 back to the sphere."], [56.75, "V3 holds at the original grip force."], [58.6, "Carry the sphere to the seat."], [62.8, "Align, lower and gently release."], [66.0, "Assembly complete. Save the grip for reuse."]]
 const save=navigator.connection?.saveData
 const motion=matchMedia('(prefers-reduced-motion: reduce)')
 let loading=false, timer, videoTimer, attempt=0, resumeMovie=false
 function discard(){
  const replacement=frame.cloneNode(false)
  replacement.removeAttribute('src')
  frame.replaceWith(replacement)
  frame=replacement
 }
 let generation=0
 const videoLabel='Video preview · 66 s'
 function clearMovie(){
  generation++
  clearTimeout(videoTimer)
  resumeMovie=false
  movie.hidden=true
  movie.pause()
  if(movie.hasAttribute('src')){movie.removeAttribute('src');movie.load()}
 }
 function offerVideo(message,retry=false){
  clearMovie()
  label.textContent='A multimodal agent learns from failed grasps and redesigns its gripper to assemble a part.'
  notice.textContent=message
  alt.hidden=false;alt.textContent=retry?'Retry video':'Play video'
 }
 function still(){offerVideo('Static preview · Video unavailable',true)}
 function pending(){
  return !movie.hidden&&!movie.paused&&!movie.ended&&!document.hidden&&visible&&movie.readyState<3
 }
 function videoTimeout(){
  clearTimeout(videoTimer)
  if(!pending())return
  notice.textContent='Loading video…'
  videoTimer=setTimeout(()=>{if(pending())still()},18000)
 }
 function playMovie(){
  const id=generation
  movie.play().catch(err=>{
   if(id!==generation||movie.hidden||err.name==='AbortError')return
   if(err.name==='NotAllowedError')offerVideo(videoLabel)
   else still()
  })
  videoTimeout()
 }
 function video(manual=false){
  clearMovie()
  alt.hidden=true
  notice.textContent=videoLabel
  movie.src='/research-lab/lab-assets/steady66.mp4'
  movie.hidden=false
  if(manual)playMovie()
  else{resumeMovie=true;visibility()}
 }
 movie.onerror=()=>{if(!movie.hidden&&movie.error)still()}
 movie.onwaiting=movie.onplay=videoTimeout
 function settled(){
  if(movie.hidden||pending())return
  clearTimeout(videoTimer)
  notice.textContent=videoLabel
 }
 movie.onplaying=movie.oncanplay=movie.onpause=movie.onended=settled
 movie.onloadeddata=()=>{if(!movie.hidden){settled();movie.ontimeupdate()}}
 movie.ontimeupdate=()=>{
  if(movie.hidden)return
  const cue=cues.find(c=>movie.currentTime<c[0])||cues[cues.length-1]
  label.textContent=cue[1]
 }
 const question=document.querySelector('#research .research-question')
 let started=false, startDelay
 const reading=()=>question?.classList.contains('typing')
 function visibility(){
  clearTimeout(startDelay)
  root.classList.remove("fading")
  const available=visible&&!document.hidden&&!reading()
  if(!started&&available&&(ready||!movie.hidden)){
   startDelay=setTimeout(()=>{
    if(motion.matches||!root.classList.contains('intro'))return takeControl()
    root.classList.add('fading')
    startDelay=setTimeout(takeControl,400)
   },5000)
  }
  const allowed=available&&started
  if(ready&&!open)send('visibility',allowed)
  if(movie.hidden)return
  if(!allowed){
   clearTimeout(videoTimer)
   if(!movie.paused){resumeMovie=true;movie.pause()}
  }else if(resumeMovie){
   resumeMovie=false;playMovie()
  }
 }
 question?.addEventListener('questionchange',visibility)
 function takeControl(){
  root.classList.remove('intro','fading')
  started=true
  clearTimeout(startDelay)
  if(open)return
  if(reading())root.dispatchEvent(new Event('questionstop'))
  else visibility()
 }
 // Forward the user's play/pause command before releasing the initial hold.
 root.addEventListener('click',takeControl)
 seek.addEventListener('input',takeControl)
 movie.addEventListener('play',takeControl)
 document.addEventListener('visibilitychange',visibility)
 function fallback(reason){
  clearTimeout(timer)
  loading=false
  discard()
  root.classList.add('backup')
  start.disabled=false;start.textContent='Retry 3D'
  label.textContent='A robot learns from failed grasps and adapts its gripper.'
  notice.textContent=reason
  alt.hidden=false;alt.textContent='Play video'
  if(save||motion.matches)offerVideo(videoLabel)
  else video()
 }
 function loadDemo(){
  if(loading||ready)return
  stopScheduling()
  loading=true
  clearMovie()
  root.classList.remove('backup')
  label.textContent=original
  alt.hidden=true
  start.disabled=true;start.textContent='Loading 3D…'
  timer=setTimeout(()=>fallback('3D timed out'),10000)
  frame.src=attempt++?'/research-lab/Lab.html?retry='+Date.now()+'#inline':frame.dataset.src
 }
 start.onclick=loadDemo
 stage.addEventListener('click',()=>{if(!attempt&&!ready&&!root.classList.contains('backup'))loadDemo()})
 alt.onclick=()=>video(true)
 let stopScheduling=()=>{}
 if(new URLSearchParams(location.search).has('video'))fallback('3D unavailable')
 else if(!save){
  // Avoid competing with first paint. A brief pass on the way to News
  // should not start the model download.
  let delay=0,idle=0
  const cancel=()=>{
   clearTimeout(delay)
   if(idle)window.cancelIdleCallback?.(idle)
   idle=0
  }
  function inView(){
   if(document.hidden)return false
   const box=root.getBoundingClientRect()
   const available=Math.max(1,Math.min(box.height,innerHeight-60))
   const shown=Math.min(innerHeight,box.bottom)-Math.max(60,box.top)
   if(location.hash==='#research'&&(innerWidth<=420||innerHeight<=520)&&box.bottom>60&&box.top<innerHeight+72)return true
   return shown/available>=(location.hash==='#research'||scrollY>50?.45:.9)
  }
  function schedule(){
   cancel()
   if(!inView())return
   delay=setTimeout(()=>{
    const begin=()=>{if(inView()&&!attempt)loadDemo()}
    if('requestIdleCallback' in window)idle=requestIdleCallback(begin,{timeout:900})
    else begin()
   },location.hash==='#research'?80:scrollY>50?240:1600)
  }
  const events=['scroll','resize','hashchange','pageshow','load']
  events.forEach(name=>window.addEventListener(name,schedule,{passive:true}))
  document.addEventListener('visibilitychange',schedule)
  const watcher=new IntersectionObserver(schedule,{threshold:[0,.45,.9,1]})
  watcher.observe(root)
  stopScheduling=()=>{
   cancel();watcher.disconnect()
   events.forEach(name=>window.removeEventListener(name,schedule))
   document.removeEventListener('visibilitychange',schedule)
  }
  schedule()
 }
 const outside=[]
 function isolate(value){
  if(!value){outside.splice(0).forEach(el=>el.inert=false);return}
  for(let node=stage;node!==document.body;node=node.parentElement){
   for(const el of node.parentElement.children)if(el!==node&&!el.inert&&el instanceof HTMLElement){el.inert=true;outside.push(el)}
  }
 }
 const full=get('Full'),solo=get('Solo')
 full.hidden=!document.fullscreenEnabled
 full.onclick=async()=>{
  try{if(document.fullscreenElement===stage)await document.exitFullscreen()
      else await stage.requestFullscreen()}
  catch{full.hidden=true}
 }
 document.addEventListener('fullscreenchange',()=>{
  full.textContent=document.fullscreenElement===stage?'Exit full screen':'Full screen'
 })
 solo.onclick=()=>{
  const url=new URL(solo.href)
  if(new URLSearchParams(location.search).has('g4')) url.searchParams.set('g4',document.documentElement.dataset.g4)
  else url.searchParams.delete('g4')
  solo.href=url.href
  send('detach')
 }
 const reveal=button=>{
  if(!ready||open)return
  storedOrbit=inspecting;displayOrbit(false)
  get('Return').textContent='Preview · '+stamp(+seek.value>=+seek.max?66:+seek.value)
  const mode=button==='Expand'?'current':+seek.value>=+seek.max?'story':'continue'
  get('Mode').textContent='Guided Tour'
  trigger=get(button);position=scrollY;offset=root.getBoundingClientRect().top;originalWidth=innerWidth;originalHeight=innerHeight
  root.style.height=root.offsetHeight+'px'
  root.classList.add('open');open=true;frame.tabIndex=0
  stage.setAttribute('role','dialog');stage.setAttribute('aria-modal','true');stage.setAttribute('aria-label','Interactive demo')
  isolate(true);get('Close').focus({preventScroll:true});send('expand',mode)
 }
 function close(){
  if(!open)return
  if(document.fullscreenElement===stage)document.exitFullscreen().catch(()=>{})
  isolate(false);open=false;root.classList.remove('open');root.style.height='';frame.tabIndex=-1
  for(const a of ['role','aria-modal','aria-label'])stage.removeAttribute(a)
  const target=innerWidth===originalWidth&&innerHeight===originalHeight?position:scrollY+root.getBoundingClientRect().top-Math.min(Math.max(48,offset),Math.max(48,(innerHeight-root.offsetHeight)/2))
  scrollTo({top:target,behavior:'instant'})
  const rect=root.getBoundingClientRect()
  visible=rect.bottom>0&&rect.top<innerHeight
  displayOrbit(storedOrbit);send('close',visible);trigger?.focus({preventScroll:true})
 }
 new IntersectionObserver(([entry])=>{
  if(open)return
  visible=entry.isIntersecting&&entry.intersectionRatio>=(visible?.08:.32)
  visibility();if(ready&&!visible)observe(false)
 },{threshold:[0,.08,.32],rootMargin:'-60px 0px 0px 0px'}).observe(root)
 window.addEventListener('message',({source,data:m})=>{
  if(source!==frame.contentWindow||m?.kind!=='lab')return
  if(m.exitOrbit)return observe(false)
  if(m.mode){
   solo.href='/research-lab/Lab.html#'+new URLSearchParams({mode:m.mode,time:m.time.toFixed(4),rate:m.rate,paused:m.paused,session:m.session})
   get('Mode').textContent=m.mode==='Explore'?'Free Exploration':'Guided Tour';return}
  if(m.close)return close()
  if(m.boot&&loading){clearTimeout(timer);timer=setTimeout(()=>fallback('3D timed out'),35000);return}
  if(m.failed&&loading){fallback('3D unavailable');return}
  if(m.ready&&loading){clearTimeout(timer);loading=false;controls.forEach(el=>el.inert=false);ready=true;root.classList.add('loaded');visibility();return}
  if(open)return
  get('Time').textContent=stamp(m.seconds)+' / '+stamp(m.length)
  line=m.ended?'What happens when the robot loses its sense of touch?':m.caption;caption()
  if(!dragging){seek.value=m.time;progress(m.time)}
  chapters.forEach((b,i)=>{
   b.toggleAttribute('data-done',i<m.act)
   if(i===m.act){b.setAttribute('aria-current','step');b.style.setProperty('--part',Math.max(8,m.progress)+'%')}
   else b.removeAttribute('aria-current')
  })
  if(active!==m.playing||m.ended||play.getAttribute('aria-label')==='Replay'){
   active=m.playing;play.setAttribute('aria-label',m.ended?'Replay':active?'Pause':'Play')
   play.querySelector('path').setAttribute('d',m.ended?'M12 4a8 8 0 1 1-8 8h2.5a5.5 5.5 0 1 0 2-4.25L11 10H4V3l2.6 2.9A8 8 0 0 1 12 4Z':active?'M6 5h4v14H6zM14 5h4v14h-4z':'M7 4L20 12 7 20Z')
  }
 })
 play.onclick=()=>{displayOrbit(false);send('toggle')}
 chapters.forEach((b,i)=>b.onclick=()=>{displayOrbit(false);send('chapter',i)})
 get('Expand').onclick=()=>reveal('Expand')
 get('Explore').onclick=()=>reveal('Explore')
 get('Close').onclick=close
 document.addEventListener('keydown',e=>{if(e.key==='Escape')close()})
})()
