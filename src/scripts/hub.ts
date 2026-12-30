const hub = document.querySelector<HTMLElement>('#hub')!;
const tabs = hub.querySelectorAll<HTMLButtonElement>('[data-filter]');
const more = hub.querySelector<HTMLButtonElement>('.more');
let category = 'all';
let limit = 10;
function restore(){
  const params = new URLSearchParams(location.search);
  const requested = params.get('category');
  category = Array.from(tabs).find(tab=>tab.dataset.filter===requested)?.dataset.filter ?? 'all';
  const page = Number(params.get('page'));
  limit = Number.isSafeInteger(page) && page>0 ? page*10 : 10;
  render();
}
function save(push:boolean){
  const url = new URL(location.href);
  const params = url.searchParams;
  if(category==='all') params.delete('category');
  else params.set('category', category);
  if(limit===10) params.delete('page');
  else params.set('page', String(limit/10));
  if(push) history.pushState(null, '', url);
  else history.replaceState(history.state, '', url);
  render(true);
}
function render(announce = false){
  let count = 0;
  tabs.forEach(tab=>tab.setAttribute('aria-pressed',String(tab.dataset.filter===category)));
  const selected = hub.querySelector<HTMLElement>('[data-filter][aria-pressed=true]');
  const bar = selected?.parentElement;
  if(selected && bar && bar.scrollWidth > bar.clientWidth){
    const item = selected.getBoundingClientRect();
    const bounds = bar.getBoundingClientRect();
    bar.scrollLeft += Math.min(0,item.left-bounds.left) + Math.max(0,item.right-bounds.right);
  }
  hub.querySelectorAll<HTMLElement>('[data-panel]').forEach(panel=>{
    panel.hidden = panel.dataset.panel!==category;
  });
  const active = document.getElementById('panel-'+category);
  if(!active) return;
  active.querySelectorAll<HTMLElement>('.entries').forEach(year=>{
    year.querySelectorAll<HTMLElement>('article').forEach(row=>{
      row.hidden = ++count>limit;
    });
    year.hidden = !year.querySelector('article:not([hidden])');
  });
  if(more) more.hidden = count<=limit;
  if(announce){
    const shown = Math.min(count, limit);
    document.getElementById('hub-status')!.textContent =
      `${selected?.innerText.trim()}: ${shown} ${shown === 1 ? 'entry' : 'entries'} shown.`;
  }
}
tabs.forEach(tab=>tab.onclick=()=>{
  if(category===tab.dataset.filter) return;
  category=tab.dataset.filter!;
  limit=10;
  save(true);
});
more?.addEventListener('click',()=>{limit+=10;save(false)});
window.addEventListener('popstate',restore);
restore();

// Store the departing entry on this history item, alongside its category and page URL.
hub.addEventListener('click', event => {
  if (!(event.target instanceof Element) || event.defaultPrevented || event.ctrlKey ||
      event.metaKey || event.altKey || event.shiftKey) return;
  const link = event.target.closest<HTMLAnchorElement>('article a[href^="/hub/"]');
  if (!link || link.target === '_blank') return;
  history.replaceState({...history.state, hubReturn:{path:link.pathname, top:window.scrollY}}, '');
});

window.addEventListener('pageshow', () => {
  const saved = history.state?.hubReturn;
  if (!saved) return;
  history.replaceState({...history.state, hubReturn:null}, '');
  const links = hub.querySelectorAll<HTMLAnchorElement>('[data-panel]:not([hidden]) article:not([hidden]) a');
  const row = Array.from(links).find(link => link.pathname === saved.path)?.closest('article');
  if (!row) return;
  requestAnimationFrame(() => {
    window.scrollTo({top:saved.top, behavior:'instant'});
    const duration = 1580;
    const on = {opacity:1};
    const off = {opacity:0};
    const reduced = matchMedia('(prefers-reduced-motion:reduce)').matches;
    row.animate(reduced ? [on, on] : [off, {...on, offset:180/duration},
      {...on, offset:1180/duration}, off], {
      pseudoElement:'::before', duration:reduced ? 1000 : duration
    });
  });
});
