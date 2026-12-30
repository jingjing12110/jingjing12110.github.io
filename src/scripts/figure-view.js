export function setupFigureView(dialog, onTap = null) {
  const view = dialog.querySelector('.figure-view');
  const surface = view.querySelector('.surface');
  // A pinch or drag must not trigger the tap-to-pause action.
  let scale = 1, offsetX = 0, offsetY = 0, gesture, dragged = false;
  function zoom(next, x, y) {
    scale = next;
    const clamp = (v, size) => Math.max(size * (1 - scale), Math.min(0, v));
    offsetX = clamp(x, surface.clientWidth);
    offsetY = clamp(y, surface.clientHeight);
    surface.style.transform = scale === 1 ? '' : `translate(${offsetX}px, ${offsetY}px) scale(${scale})`;
  }
  function trackTouches({targetTouches}) {
    const [a, b = a] = targetTouches;
    if (!a) {
      gesture = null;
      return;
    }
    if (targetTouches.length > 1) dragged = true;
    const {left, top} = view.getBoundingClientRect();
    const x = (a.clientX + b.clientX) / 2 - left;
    const y = (a.clientY + b.clientY) / 2 - top;
    const distance = Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY);
    if (!gesture || gesture.count !== targetTouches.length) {
      gesture = {count:targetTouches.length, x, y, distance, scale, offsetX, offsetY};
      return;
    }
    if (Math.hypot(x - gesture.x, y - gesture.y) > 6) dragged = true;
    const next = Math.min(4, Math.max(1, gesture.scale * (gesture.distance ? distance / gesture.distance : 1)));
    const ratio = next / gesture.scale;
    zoom(next, x - (gesture.x - gesture.offsetX) * ratio, y - (gesture.y - gesture.offsetY) * ratio);
  }
  for (const event of ['touchstart', 'touchmove', 'touchend', 'touchcancel']) {
    view.addEventListener(event, trackTouches, {passive:true});
  }
  view.onpointerdown = event => { if (event.isPrimary) dragged = false; };
  if (onTap) view.onclick = () => { if (!dragged) onTap(); };
  dialog.querySelector('.close').onclick = () => dialog.close();
  dialog.addEventListener('click', event => {
    if (event.target !== dialog) return;
    const {left, right, top, bottom} = dialog.getBoundingClientRect();
    if (event.clientX < left || event.clientX > right || event.clientY < top || event.clientY > bottom) dialog.close();
  });
  dialog.addEventListener('close', () => {
    gesture = null;
    zoom(1, 0, 0);
  });
}
