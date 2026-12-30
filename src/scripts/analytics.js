// Inline only in configured production builds. Never block navigation on analytics.
(() => {
  const {site, id} = document.currentScript.dataset;
  if (!id || location.origin !== site || navigator.webdriver) return;

  function excluded() {
    if (navigator.doNotTrack === '1' || navigator.globalPrivacyControl) return true;
    try {
      return localStorage.getItem('umami.disabled') === '1';
    } catch {
      return true;
    }
  }
  if (excluded()) return;

  // Only send paths and referring origins, never query strings or fragments.
  window.filterUmamiPayload = (type, payload) => {
    if (excluded()) return false;
    const clean = {...payload, url:location.pathname};
    if (payload.referrer) {
      try {
        clean.referrer = new URL(payload.referrer).origin;
      } catch {
        delete clean.referrer;
      }
    }
    return clean;
  };

  const script = document.createElement('script');
  script.async = true;
  script.src = 'https://cloud.umami.is/script.js';
  script.referrerPolicy = 'strict-origin';
  Object.assign(script.dataset, {
    websiteId:id, domains:location.hostname, doNotTrack:'true',
    excludeHash:'true', excludeSearch:'true', beforeSend:'filterUmamiPayload',
    // Each Astro page is a full navigation. Filters use history, not pageviews.
    autoTrack:'false'
  });

  function track(...args) {
    if (excluded()) return;
    try {
      Promise.resolve(window.umami.track(...args)).catch(() => {});
    } catch {
      // A blocked or unavailable tracker must not affect the page.
    }
  }

  const passive = {capture:true, passive:true};

  function resourceClick(event) {
    if (!event.isTrusted) return;
    const link = event.target.closest?.('#publications article footer a, .hub-links a');
    if (!link) return;
    const resource = link.textContent.trim();
    const paper = link.closest('#publications article');
    if (paper) return track('publication-click', {paper:paper.id, resource});

    const entry = link.closest('article[data-category]');
    const title = entry?.dataset.hubTitle || document.querySelector('main .page-title, main h2')?.textContent;
    track('hub-resource-click', {
      category:entry?.dataset.category || location.pathname.split('/')[2],
      title:title?.trim().slice(0,150), resource
    });
  }

  // One counter, no interaction details. Range changes commit once per drag.
  function observeDemo() {
    const lab = document.getElementById('researchLab');
    if (!lab) return;
    const count = () => track('research-demo');
    function controls(root) {
      root.addEventListener('click', event => {
        if (event.isTrusted && event.target.closest?.('button,a[href]')) count();
      }, passive);
      root.addEventListener('change', event => {
        if (event.isTrusted && event.target.matches('input[type=range]')) count();
      }, passive);
    }
    controls(lab);

    // The same-origin scene can be loaded lazily or replaced on retry.
    const observed = new WeakSet();
    function attach(frame) {
      const scene = frame?.contentDocument;
      if (!scene || observed.has(scene)) return;
      observed.add(scene);
      controls(scene);
      let dragging = false;
      let lastWheel = -Infinity;
      scene.addEventListener('pointerdown', event => {
        if (event.isPrimary) dragging = false;
      }, passive);
      scene.addEventListener('pointermove', event => {
        if (!event.isTrusted || !event.buttons || dragging || !event.target.matches('body > canvas')) return;
        dragging = true;
        count();
      }, passive);
      scene.addEventListener('wheel', event => {
        if (!event.isTrusted || !event.target.matches('body > canvas')) return;
        if (event.timeStamp - lastWheel > 400) count();
        lastWheel = event.timeStamp;
      }, passive);
    }
    lab.addEventListener('load', event => {
      if (event.target.id === 'labFrame') attach(event.target);
    }, passive);
    attach(lab.querySelector('#labFrame'));
  }

  // A reading band works even for sections several screens tall.
  function observeSections() {
    const sections = document.querySelectorAll('#about, #research, #news, #publications');
    if (!sections.length || !window.IntersectionObserver) return;
    const seen = new Set();
    const timers = new Map();
    let observer;
    function changed(entries) {
      for (const {target,isIntersecting} of entries) {
        clearTimeout(timers.get(target));
        if (!isIntersecting || document.hidden || seen.has(target)) continue;
        timers.set(target, setTimeout(() => {
          if (document.hidden) return;
          seen.add(target);
          observer.unobserve(target);
          track('section-view', {section:target.id});
        }, 1500));
      }
    }
    function refresh() {
      observer?.disconnect();
      timers.forEach(clearTimeout);
      timers.clear();
      if (document.hidden) return;
      const height = document.documentElement.clientHeight;
      observer = new IntersectionObserver(changed, {
        rootMargin:'-'+Math.floor(height*.25)+'px 0px -'+Math.floor(height*.65)+'px 0px'
      });
      sections.forEach(section => {
        if (!seen.has(section)) observer.observe(section);
      });
    }
    window.addEventListener('resize', refresh);
    document.addEventListener('visibilitychange', refresh);
    refresh();
  }

  script.onload = () => {
    if (!window.umami?.track || excluded()) return;
    track();
    document.addEventListener('click', resourceClick, passive);
    observeDemo();
    observeSections();
  };
  document.head.append(script);
})();
