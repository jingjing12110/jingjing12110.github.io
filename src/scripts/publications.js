import {setupFigurePlayer} from './figure-player.js';
const section = document.getElementById('publications');
const filters = section.querySelectorAll('[data-topic]');
const papers = [...section.querySelectorAll('article')].map(element => ({
  element, topics: JSON.parse(element.dataset.topics)
}));

// Topic filters use publication order unless explicitly curated.
const list = section.querySelector('#list');
const originalOrder = [...list.children];
const allOrder = [...originalOrder];
for (const heading of list.querySelectorAll('.year')) {
  const start = allOrder.indexOf(heading) + 1;
  let end = start;
  while (allOrder[end]?.matches('article')) end++;
  const group = allOrder.slice(start, end);
  group.sort((a, b) => Number(b.hasAttribute('data-first-author')) - Number(a.hasAttribute('data-first-author')));
  allOrder.splice(start, group.length, ...group);
}

function curatedOrder(ids) {
  return [
    ...ids.map(id => originalOrder.find(node => node.id === id)).filter(Boolean),
    ...originalOrder.filter(node => !ids.includes(node.id))
  ];
}

const topicOrders = new Map([
  ['All', allOrder],
  ['Reasoning', curatedOrder(['paper1', 'paper9'])],
  // X-GGM, LiVLR, Unseen Compositions.
  ['GNNs', curatedOrder(['paper5', 'paper4', 'paper14'])],
  // MixPHM, CIB.
  ['VLMs', curatedOrder(['paper3', 'paper2'])],
  // CoRL, Corvid, Never Stop Learning, RSAT.
  ['MLLMs · VLAs', curatedOrder(['paper0', 'paper1', 'paper8', 'paper10'])]
]);
let currentOrder = originalOrder;

function select(topic) {
  if (section.querySelector('[data-topic][aria-pressed=true]')?.dataset.topic !== topic) {
    resetPlayback();
  }
  const order = topicOrders.get(topic) ?? originalOrder;
  if (order !== currentOrder) {
    list.replaceChildren(...order);
    currentOrder = order;
  }
  section.classList.toggle('show-all', topic === 'All');
  for (const button of filters) {
    button.setAttribute('aria-pressed', String(button.dataset.topic === topic));
  }
  for (const {element, topics} of papers) {
    element.hidden = topic !== 'All' && !topics.includes(topic);
  }
  scheduleFigure();
}

for (const button of filters) {
  button.addEventListener('click', () => {
    select(button.dataset.topic);
    const count = papers.filter(({element}) => !element.hidden).length;
    document.getElementById('publications-status').textContent =
      `${button.dataset.topic}: ${count} ${count === 1 ? 'publication' : 'publications'} shown.`;
    history.replaceState({...history.state, topic:button.dataset.topic}, '');
  });
}

// Keep existing links from project pages and the former All Publications heading working.
function revealLinkedPaper() {
  const id = location.hash.slice(1);
  const paper = papers.find(({element}) => element.id === id);
  if (id === 'all' || paper?.element.hidden) {
    select('All');
    (paper?.element || section).scrollIntoView();
  }
  if (paper) {
    const row = paper.element;
    const highlight = {backgroundColor:'var(--hover-surface)', borderRadius:'var(--row-radius)'};
    const clear = {backgroundColor:'transparent', borderRadius:'var(--row-radius)'};
    if (reduced.matches) {
      row.animate([highlight, highlight], 1000);
    } else {
      row.animate([clear, {...highlight, offset:180/1580}, {...highlight, offset:1180/1580}, clear], 1580);
    }
  }
}
function restoreTopic() {
  const saved = history.state?.topic;
  if ([...filters].some(button => button.dataset.topic === saved)) {
    select(saved);
  } else {
    revealLinkedPaper();
    const topic = section.querySelector('[data-topic][aria-pressed=true]').dataset.topic;
    history.replaceState({...history.state, topic}, '');
  }
}
window.addEventListener('popstate', restoreTopic);

// A still frame also serves readers who disable JavaScript or prefer less motion.
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const dialog = section.querySelector('dialog');
const startRatio = .6, stopRatio = .3;
const dwellMs = 300, hoverMs = 180, leaveMs = 300;
const finished = new WeakSet();
const eligible = new Set();
let playing, hovered, pointing, source;
let dwellTimer, cycleTimer, hoverTimer, leaveTimer;

function suspended() {
  return document.hidden || reduced.matches || dialog.open;
}

function stopFigure() {
  clearTimeout(cycleTimer);
  clearTimeout(leaveTimer);
  if (!playing) return;
  playing.onload = playing.onerror = null;
  playing.src = playing.dataset.poster;
  playing = source = null;
}

function resetPlayback() {
  clearTimeout(dwellTimer);
  clearTimeout(hoverTimer);
  hovered = pointing = null;
  stopFigure();
}

function playFigure(img, reason) {
  if (suspended() || !img.getClientRects().length) return;
  if (playing === img) return;
  stopFigure();
  playing = img;
  source = reason;
  img.onload = () => {
    if (playing !== img) return;
    cycleTimer = setTimeout(() => {
      finished.add(img);
      // SVGs loop natively. Once the first pass ends, only hover keeps it alive.
      if (hovered === img) source = 'hover';
      else if (source !== 'hover') stopFigure();
    }, Number(img.dataset.cycle));
  };
  img.onerror = () => {
    finished.add(img);
    stopFigure();
  };
  img.src = img.closest('a').href;
}

// Choose the focus before checking completion: never queue neighbouring papers.
function focusFigure() {
  if (suspended() || hovered || source === 'hover') return;
  let best, distance = Infinity;
  for (const img of eligible) {
    const rect = img.getBoundingClientRect();
    if (!rect.height) continue;
    const offset = Math.abs((rect.top + rect.bottom - innerHeight) / 2);
    if (offset < distance) {
      best = img;
      distance = offset;
    }
  }
  if (!best || best === playing || source === 'keyboard') return;
  if (finished.has(best)) stopFigure();
  else playFigure(best, 'auto');
}

function scheduleFigure() {
  clearTimeout(dwellTimer);
  if (!suspended() && eligible.size) dwellTimer = setTimeout(focusFigure, dwellMs);
}

function refreshFigures() {
  if (suspended()) resetPlayback();
  else scheduleFigure();
}

function leaveFigure(img) {
  if (pointing === img) {
    clearTimeout(hoverTimer);
    pointing = null;
  }
  if (hovered !== img) return;
  hovered = null;
  if (playing === img && source === 'hover') {
    leaveTimer = setTimeout(stopFigure, leaveMs);
  }
}

if ('IntersectionObserver' in window) {
  const observer = new IntersectionObserver(entries => {
    for (const {target, intersectionRatio} of entries) {
      if (intersectionRatio >= startRatio) eligible.add(target);
      else eligible.delete(target);
      if (intersectionRatio < stopRatio) {
        leaveFigure(target);
        if (playing === target) stopFigure();
      }
    }
    scheduleFigure();
  }, {threshold: [0, .001, stopRatio, startRatio]});
  section.querySelectorAll('img[data-poster][data-cycle]').forEach(img => {
    observer.observe(img);
    // Scrolling beneath a stationary pointer must not count as a hover request.
    img.addEventListener('pointermove', event => {
      if (event.pointerType !== 'mouse' || pointing === img || suspended()) return;
      pointing = img;
      const activate = () => {
        if (pointing !== img || suspended()) return;
        clearTimeout(leaveTimer);
        hovered = img;
        playFigure(img, 'hover');
      };
      if (source === 'hover') activate();
      else hoverTimer = setTimeout(activate, hoverMs);
    });
    img.addEventListener('pointerleave', () => leaveFigure(img));
    img.closest('a').addEventListener('focus', event => {
      if (event.target.matches(':focus-visible')) {
        resetPlayback();
        playFigure(img, 'keyboard');
      }
    });
  });
  window.addEventListener('scroll', scheduleFigure, {passive:true});
  window.addEventListener('resize', scheduleFigure);
}
restoreTopic();
reduced.addEventListener('change', refreshFigures);
document.addEventListener('visibilitychange', refreshFigures);

setupFigurePlayer(section, dialog, reduced, refreshFigures);
