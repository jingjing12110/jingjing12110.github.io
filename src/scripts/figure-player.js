import {setupFigureView} from './figure-view.js';

// The modal owns its SVG clock. Thumbnails remain independent poster/animation pairs.
export function setupFigurePlayer(section, dialog, reduced, refreshFigures) {
  const view = dialog.querySelector('.figure-view');
  const surface = view.querySelector('.surface');
  const poster = surface.querySelector('img');
  const controls = dialog.querySelector('.controls');
  const toggle = controls.querySelector('.toggle');
  const slider = controls.querySelector('input');
  const clock = controls.querySelector('.clock');
  let svg, duration, totalTime, frame, animationFrame, scrubbing, resumeAfterSeek, resumeOnShow;

  // These teasers crossfade back to the opening scene in the last 5%.
  const resetTails = new Set(['se-mmagents', 'corl', 'mixphm', 'x-ggm']);
  let holdAt, elapsed, holdStarted, playing;

  function format(seconds) {
    const minutes = String(Math.floor(seconds / 60)).padStart(2, '0');
    const whole = String(Math.floor(seconds % 60)).padStart(2, '0');
    return minutes + ':' + whole;
  }
  // Keep the original duration while holding the last useful frame.
  function position() {
    if (!playing) return elapsed;
    return Math.min(duration, holdStarted == null
      ? svg.getCurrentTime()
      : elapsed + (performance.now() - holdStarted) / 1000);
  }
  function syncFrame(t) {
    elapsed = t;
    holdStarted = null;
    svg.pauseAnimations();
    svg.setCurrentTime(Math.min(t, holdAt));
    if (playing) {
      if (t >= holdAt) holdStarted = performance.now();
      else svg.unpauseAnimations();
    }
  }
  function render() {
    const t = position();
    slider.value = String(t);
    slider.style.setProperty('--progress', (100 * t / duration) + '%');
    const text = (t >= duration ? totalTime : format(t)) + ' / ' + totalTime;
    if (clock.textContent !== text) {
      clock.textContent = text;
      slider.setAttribute('aria-valuetext', text);
    }
  }
  function tick() {
    const t = position();
    if (t >= duration) {
      setPlaying(false);
      return;
    }
    if (holdStarted == null && t >= holdAt) syncFrame(t);
    render();
    animationFrame = requestAnimationFrame(tick);
  }
  function setPlaying(play) {
    cancelAnimationFrame(animationFrame);
    if (!svg) return;
    const t = position();
    playing = play;
    syncFrame(play && t >= duration ? 0 : t);
    const label = play ? 'Pause' : 'Play';
    toggle.setAttribute('aria-label', label);
    toggle.title = label + ' (Space)';
    if (play) tick();
    else render();
  }
  function seek(t) {
    syncFrame(Math.max(0, Math.min(duration, t)));
    if (elapsed >= duration) {
      resumeAfterSeek = false;
      setPlaying(false);
    } else render();
  }
  function restart() {
    seek(0);
    setPlaying(true);
  }
  function togglePlayback() {
    if (svg && !scrubbing) setPlaying(!playing);
  }
  toggle.onclick = togglePlayback;
  controls.querySelector('.restart').onclick = restart;
  slider.onpointerdown = event => {
    if (event.button !== 0 || scrubbing) return;
    scrubbing = true;
    resumeAfterSeek = playing;
    setPlaying(false);
  };
  slider.oninput = () => seek(slider.valueAsNumber);
  function finishSeek() {
    if (!scrubbing) return;
    scrubbing = false;
    if (resumeAfterSeek && !document.hidden) setPlaying(true);
  }
  window.addEventListener('pointerup', finishSeek);
  window.addEventListener('pointercancel', finishSeek);
  dialog.addEventListener('keydown', event => {
    if (!svg || scrubbing || event.altKey || event.metaKey || event.ctrlKey) return;
    if (event.code === 'Space') {
      if (!event.repeat) togglePlayback();
    } else if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      seek(position() + (event.key === 'ArrowLeft' ? -1 : 1));
    } else if (event.key.toLowerCase() === 'r') restart();
    else return;
    event.preventDefault();
  });
  reduced.addEventListener('change', () => {
    if (reduced.matches) {
      resumeAfterSeek = resumeOnShow = false;
      setPlaying(false);
    }
  });
  document.addEventListener('visibilitychange', () => {
    if (!svg) return;
    if (document.hidden) {
      resumeOnShow = playing;
      setPlaying(false);
    } else if (resumeOnShow) setPlaying(true);
  });

  function clearPlayer() {
    cancelAnimationFrame(animationFrame);
    svg = null;
    frame?.remove();
    frame = null;
    poster.hidden = false;
    poster.removeAttribute('src');
    controls.hidden = true;
    view.classList.remove('ready');
    scrubbing = resumeAfterSeek = resumeOnShow = false;
  }

  function openFigure(link) {
    const img = link.querySelector('img');
    const title = link.closest('article').querySelector('.paper-title').textContent.trim();
    dialog.setAttribute('aria-label', title);
    poster.src = img.dataset.poster || link.href;
    dialog.showModal();
    refreshFigures();
    duration = Number(img.dataset.cycle) / 1000;
    const name = link.pathname.split('/').pop().replace(/\.svg$/, '');
    holdAt = resetTails.has(name) ? duration * .95 : duration - .02;
    playing = false;
    if (!duration || link.origin !== location.origin) return;

    const fraction = String(duration).split('.')[1];
    totalTime = format(duration) + (fraction ? '.' + fraction : '');

    // Isolate SVG styles and fragment IDs; permit DOM access but no embedded scripts.
    const child = document.createElement('iframe');
    child.setAttribute('sandbox', 'allow-same-origin');
    child.tabIndex = -1;
    child.title = title;
    child.hidden = true;
    frame = child;
    child.onload = () => {
      if (child !== frame || !dialog.open) return;
      const root = child.contentDocument?.documentElement;
      if (!root?.pauseAnimations) {
        child.remove();
        return;
      }
      svg = root;
      // Prevent a loop even if the browser defers the last animation frame.
      for (const animation of svg.querySelectorAll('[repeatCount="indefinite"]')) {
        animation.setAttribute('end', duration + 's');
        animation.setAttribute('fill', 'freeze');
      }
      svg.setAttribute('width', '100%');
      svg.setAttribute('height', '100%');
      poster.hidden = true;
      child.hidden = false;
      controls.hidden = false;
      view.classList.add('ready');
      slider.max = String(duration);
      seek(0);
      setPlaying(!reduced.matches && !document.hidden);
    };
    child.src = link.href;
    surface.append(child);
  }
  section.querySelectorAll('.media a').forEach(link => {
    link.addEventListener('click', event => {
      if (!dialog.showModal || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      openFigure(link);
    });
  });

  setupFigureView(dialog, togglePlayback);
  dialog.addEventListener('close', () => {
    clearPlayer();
    refreshFigures();
  });
}
