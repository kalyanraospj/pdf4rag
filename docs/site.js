(function () {
  'use strict';

  /* Progressive enhancement flag so mobile nav degrades cleanly without JS */
  document.documentElement.classList.add('js-enabled');

  var ICON_COPY = '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true"><rect x="5.5" y="5.5" width="8" height="8" rx="1.5" stroke="currentColor" stroke-width="1.4"/><path d="M10.5 5.5V3.5C10.5 2.67 9.83 2 9 2H3.5C2.67 2 2 2.67 2 3.5V9C2 9.83 2.67 10.5 3.5 10.5H5.5" stroke="currentColor" stroke-width="1.4"/></svg>';
  var ICON_CHECK = '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M3.5 8.5L6.5 11.5L12.5 4.5" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  var ICON_SUN = '<svg width="16" height="16" viewBox="0 0 20 20" fill="none" aria-hidden="true"><circle cx="10" cy="10" r="3.5" stroke="currentColor" stroke-width="1.6"/><path d="M10 2.5V4.2M10 15.8V17.5M2.5 10H4.2M15.8 10H17.5M4.7 4.7L5.9 5.9M14.1 14.1L15.3 15.3M15.3 4.7L14.1 5.9M5.9 14.1L4.7 15.3" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>';
  var ICON_MOON = '<svg width="16" height="16" viewBox="0 0 20 20" fill="none" aria-hidden="true"><path d="M16.2 12.6A6.8 6.8 0 0 1 7.4 3.8a6.8 6.8 0 1 0 8.8 8.8Z" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  var ICON_UP = '<svg width="18" height="18" viewBox="0 0 20 20" fill="none" aria-hidden="true"><path d="M10 15.5V4.5M5.5 9L10 4.5L14.5 9" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  var ICON_LINK = '<svg width="15" height="15" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M6.8 9.2a3 3 0 0 0 4.24 0l2-2a3 3 0 0 0-4.24-4.24l-1.1 1.1" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/><path d="M9.2 6.8a3 3 0 0 0-4.24 0l-2 2a3 3 0 0 0 4.24 4.24l1.1-1.1" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/></svg>';
  var ICON_CLOSE = '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M4 4L12 12M12 4L4 12" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>';

  /* Shared polite live region for screen-reader feedback */
  function getStatusRegion() {
    var el = document.getElementById('copy-status');
    if (!el) {
      el = document.createElement('div');
      el.id = 'copy-status';
      el.className = 'sr-only';
      el.setAttribute('aria-live', 'polite');
      el.setAttribute('aria-atomic', 'true');
      document.body.appendChild(el);
    }
    return el;
  }

  function announce(msg) {
    var region = getStatusRegion();
    region.textContent = '';
    setTimeout(function () {
      region.textContent = msg;
    }, 20);
  }

  function copyText(text) {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      return navigator.clipboard.writeText(text).catch(function () {
        return fallbackCopy(text);
      });
    }
    return fallbackCopy(text);
  }

  function fallbackCopy(text) {
    return new Promise(function (resolve, reject) {
      try {
        var ta = document.createElement('textarea');
        ta.value = text;
        ta.setAttribute('readonly', '');
        ta.style.position = 'fixed';
        ta.style.top = '-9999px';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        var ok = document.execCommand('copy');
        document.body.removeChild(ta);
        if (ok) resolve();
        else reject(new Error('execCommand failed'));
      } catch (err) {
        reject(err);
      }
    });
  }

  function renderCopyContent(btn, state) {
    var orig = btn.dataset.origLabel || 'Copy';
    if (state === 'copied') {
      btn.innerHTML = ICON_CHECK + '<span>Copied</span>';
    } else if (state === 'failed') {
      btn.innerHTML = '<span>Copy failed</span>';
    } else {
      btn.innerHTML = ICON_COPY + '<span>' + orig + '</span>';
    }
  }

  function wireCopyButton(btn, getTextFn) {
    if (btn.dataset.copyWired === 'true') return;
    btn.dataset.copyWired = 'true';
    btn.dataset.origLabel = (btn.textContent || 'Copy').trim();
    renderCopyContent(btn, 'idle');
    btn.addEventListener('click', function () {
      var text = getTextFn();
      if (!text) return;
      copyText(text).then(function () {
        renderCopyContent(btn, 'copied');
        btn.classList.add('is-copied');
        announce('Copied to clipboard');
        clearTimeout(btn._copyTimer);
        btn._copyTimer = setTimeout(function () {
          renderCopyContent(btn, 'idle');
          btn.classList.remove('is-copied');
        }, 1800);
      }).catch(function () {
        renderCopyContent(btn, 'failed');
        btn.classList.remove('is-copied');
        announce('Copy failed. Please select and copy manually.');
        clearTimeout(btn._copyTimer);
        btn._copyTimer = setTimeout(function () {
          renderCopyContent(btn, 'idle');
        }, 2000);
      });
    });
  }

  /* 1. Mobile navigation drawer */
  var toggle = document.querySelector('.nav-toggle');
  var drawer = document.getElementById('mobile-nav');
  if (toggle && drawer) {
    function setDrawer(open) {
      toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
      toggle.setAttribute('aria-label', open ? 'Close navigation menu' : 'Open navigation menu');
      drawer.hidden = !open;
    }

    toggle.addEventListener('click', function () {
      setDrawer(toggle.getAttribute('aria-expanded') !== 'true');
    });

    drawer.querySelectorAll('a').forEach(function (link) {
      link.addEventListener('click', function () {
        setDrawer(false);
      });
    });

    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && toggle.getAttribute('aria-expanded') === 'true') {
        setDrawer(false);
        toggle.focus();
      }
    });

    document.addEventListener('click', function (e) {
      if (
        toggle.getAttribute('aria-expanded') === 'true' &&
        !drawer.contains(e.target) &&
        !toggle.contains(e.target)
      ) {
        setDrawer(false);
      }
    });

    window.addEventListener('resize', function () {
      if (window.innerWidth > 900 && toggle.getAttribute('aria-expanded') === 'true') {
        setDrawer(false);
      }
    });
  }

  /* 2. Existing explicit copy buttons */
  document.querySelectorAll('.copy-btn[data-copy], .copy-btn[data-copy-text]').forEach(function (btn) {
    wireCopyButton(btn, function () {
      var literal = btn.getAttribute('data-copy-text');
      if (literal) return literal;
      var target = document.getElementById(btn.getAttribute('data-copy'));
      return target ? target.innerText : '';
    });
  });

  /* 3. Auto-inject contextual Copy buttons on .code-win blocks */
  document.querySelectorAll('.code-win').forEach(function (win) {
    var bar = win.querySelector('.code-bar');
    var code = win.querySelector('pre code');
    if (!bar || !code || bar.querySelector('.copy-btn')) return;

    var titleSpan = bar.querySelector(':scope > span:first-child');
    var snippetLabel = titleSpan ? titleSpan.textContent.trim() : 'code snippet';

    var btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'copy-btn';
    btn.textContent = 'Copy';
    btn.setAttribute('aria-label', 'Copy ' + snippetLabel);

    var spans = bar.querySelectorAll(':scope > span');
    if (spans.length >= 2) {
      var meta = spans[spans.length - 1];
      var actions = document.createElement('span');
      actions.className = 'code-bar-actions';
      bar.insertBefore(actions, meta);
      actions.appendChild(meta);
      actions.appendChild(btn);
    } else {
      bar.appendChild(btn);
    }

    wireCopyButton(btn, function () {
      return code.innerText;
    });
  });

  /* 4. Single-pass non-destructive syntax highlighter */
  function escapeHtml(s) {
    return s
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
  }

  var LANG_PATTERNS = {
    python: /(#.*$)|("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|\b(import|from|as|with|open|for|in|if|else|return|def|class|True|False|None|print|next)\b/g,
    rust: /(\/\/.*$)|("(?:\\.|[^"\\])*")|\b(use|fn|let|mut|pub|struct|enum|impl|match|if|else|return|Ok|Err|Result|Some|None)\b/g,
    shell: /(#.*$)|("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|\b(pip|uv|uvx|cargo|git|cd|export|python|python3|pdf4rag|install|add|clone)\b/g,
    json: /("(?:\\.|[^"\\])*")|\b(true|false|null)\b/g
  };

  function highlightLine(line, lang) {
    var re = LANG_PATTERNS[lang];
    if (!re) return escapeHtml(line);
    re.lastIndex = 0;
    var out = '';
    var last = 0;
    var m;
    while ((m = re.exec(line)) !== null) {
      if (m.index > last) out += escapeHtml(line.slice(last, m.index));
      var tok = escapeHtml(m[0]);
      if (lang === 'json') {
        out += m[1] ? '<span class="tok-s">' + tok + '</span>' : '<span class="tok-k">' + tok + '</span>';
      } else if (m[1]) {
        out += '<span class="tok-c">' + tok + '</span>';
      } else if (m[2]) {
        out += '<span class="tok-s">' + tok + '</span>';
      } else {
        out += '<span class="tok-k">' + tok + '</span>';
      }
      last = re.lastIndex;
    }
    if (last < line.length) out += escapeHtml(line.slice(last));
    return out;
  }

  function detectLang(label) {
    var lower = (label || '').toLowerCase();
    if (lower.indexOf('shell') !== -1 || lower.indexOf('cli') !== -1 || lower.indexOf('bash') !== -1) return 'shell';
    if (lower.indexOf('json') !== -1) return 'json';
    if (lower.indexOf('rust') !== -1 || lower.indexOf('.rs') !== -1) return 'rust';
    if (lower.indexOf('python') !== -1 || lower.indexOf('.py') !== -1) return 'python';
    return '';
  }

  function highlightCodeElement(codeEl, lang) {
    if (!codeEl || !lang || !LANG_PATTERNS[lang]) return;
    var raw = codeEl.textContent || '';
    codeEl.innerHTML = raw.split('\n').map(function (l) {
      return highlightLine(l, lang);
    }).join('\n');
  }

  document.querySelectorAll('.code-win').forEach(function (win) {
    var code = win.querySelector('pre code');
    if (!code || code.querySelector('[class^="tok-"]')) return;
    var firstSpan = win.querySelector('.code-bar > span');
    var lang = detectLang(firstSpan ? firstSpan.textContent : '');
    if (lang) highlightCodeElement(code, lang);
  });

  /* 5. Header Light/Dark theme toggle */
  (function initThemeToggle() {
    var root = document.documentElement;
    var saved = null;
    try { saved = localStorage.getItem('pdf4rag-theme'); } catch (_) {}
    if (saved === 'light' || saved === 'dark') {
      root.setAttribute('data-theme', saved);
    }

    function effectiveTheme() {
      var explicit = root.getAttribute('data-theme');
      if (explicit === 'light' || explicit === 'dark') return explicit;
      return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
    }

    var navInner = document.querySelector('header.nav .nav-inner');
    if (!navInner) return;

    var btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'theme-toggle';

    function syncLabel() {
      var cur = effectiveTheme();
      var nextLabel = cur === 'dark' ? 'light' : 'dark';
      btn.innerHTML = cur === 'dark' ? ICON_SUN : ICON_MOON;
      btn.setAttribute('aria-label', 'Switch to ' + nextLabel + ' theme');
      btn.setAttribute('title', 'Switch to ' + nextLabel + ' theme');
      btn.setAttribute('aria-pressed', cur === 'dark' ? 'true' : 'false');
    }
    syncLabel();

    btn.addEventListener('click', function () {
      var next = effectiveTheme() === 'dark' ? 'light' : 'dark';
      root.classList.add('theme-switching');
      root.setAttribute('data-theme', next);
      void root.offsetHeight;
      try { localStorage.setItem('pdf4rag-theme', next); } catch (_) {}
      syncLabel();
      announce('Switched to ' + next + ' theme');
      requestAnimationFrame(function () {
        root.classList.remove('theme-switching');
      });
    });

    var navToggle = navInner.querySelector('.nav-toggle');
    var controls = document.createElement('div');
    controls.className = 'nav-controls';
    controls.appendChild(btn);
    if (navToggle) {
      navInner.insertBefore(controls, navToggle);
      controls.appendChild(navToggle);
    } else {
      navInner.appendChild(controls);
    }
  })();

  /* 6. Reading progress bar */
  (function initProgressBar() {
    var bar = document.getElementById('progress');
    if (!bar) {
      bar = document.createElement('div');
      bar.id = 'progress';
      bar.className = 'progress';
      bar.setAttribute('aria-hidden', 'true');
      document.body.insertBefore(bar, document.body.firstChild);

      var onScroll = function () {
        var h = document.documentElement.scrollHeight - window.innerHeight;
        var pct = h > 0 ? Math.min(1, Math.max(0, window.scrollY / h)) : 0;
        bar.style.transform = 'scaleX(' + pct.toFixed(4) + ')';
      };
      window.addEventListener('scroll', onScroll, { passive: true });
      onScroll();
    }
  })();

  /* 7. Floating Back-to-Top button */
  (function initBackToTop() {
    var btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'back-to-top';
    btn.setAttribute('aria-label', 'Back to top');
    btn.setAttribute('title', 'Back to top');
    btn.innerHTML = ICON_UP;
    document.body.appendChild(btn);

    function syncVisibility() {
      var show = window.scrollY > 520;
      btn.classList.toggle('is-visible', show);
      btn.tabIndex = show ? 0 : -1;
      btn.setAttribute('aria-hidden', show ? 'false' : 'true');
    }

    btn.addEventListener('click', function () {
      var reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      window.scrollTo({ top: 0, behavior: reduced ? 'auto' : 'smooth' });
    });

    window.addEventListener('scroll', syncVisibility, { passive: true });
    syncVisibility();
  })();

  /* 8. Dynamic horizontal scroll affordance & keyboard scrolling for wide tables */
  var scrollableRegions = Array.prototype.slice.call(document.querySelectorAll('.table-wrap'));

  function updateScrollableRegion(el) {
    var overflows = el.scrollWidth > el.clientWidth + 2;
    el.classList.toggle('is-scrollable', overflows);
    if (overflows) {
      if (!el.hasAttribute('tabindex')) el.setAttribute('tabindex', '0');
      var atEnd = el.scrollLeft + el.clientWidth >= el.scrollWidth - 4;
      el.classList.toggle('is-scrolled-end', atEnd);
    } else {
      el.classList.remove('is-scrolled-end');
    }
  }

  function refreshScrollableRegions() {
    scrollableRegions.forEach(updateScrollableRegion);
  }

  scrollableRegions.forEach(function (el) {
    var prev = el.previousElementSibling;
    if (!(prev && prev.classList.contains('scroll-hint'))) {
      var hint = document.createElement('p');
      hint.className = 'scroll-hint';
      hint.textContent = 'Scroll table horizontally →';
      el.parentNode.insertBefore(hint, el);
    }
    el.addEventListener('scroll', function () { updateScrollableRegion(el); }, { passive: true });
  });
  window.addEventListener('resize', refreshScrollableRegions);

  /* 9. Accessible ARIA tab groups (.tab-btn[data-group]) */
  (function initTabGroups() {
    var allTabs = Array.prototype.slice.call(document.querySelectorAll('.tab-btn[data-group]'));
    if (!allTabs.length) {
      refreshScrollableRegions();
      return;
    }
    document.documentElement.classList.add('js-tabs');

    var groups = {};
    allTabs.forEach(function (tab) {
      var g = tab.getAttribute('data-group');
      if (!groups[g]) groups[g] = [];
      groups[g].push(tab);
    });

    Object.keys(groups).forEach(function (g) {
      var tabs = groups[g];
      var panels = Array.prototype.slice.call(
        document.querySelectorAll('[role="tabpanel"][data-group="' + g + '"]')
      );
      if (!panels.length) return;

      function activate(targetId) {
        tabs.forEach(function (t) {
          var active = t.getAttribute('aria-controls') === targetId;
          t.setAttribute('aria-selected', active ? 'true' : 'false');
          t.setAttribute('tabindex', active ? '0' : '-1');
        });
        panels.forEach(function (p) {
          p.setAttribute('data-hidden', p.id === targetId ? 'false' : 'true');
        });
        refreshScrollableRegions();
        if (typeof requestAnimationFrame === 'function') {
          requestAnimationFrame(refreshScrollableRegions);
        }
      }

      tabs.forEach(function (tab, i) {
        if (tab.dataset.tabWired === 'true') return;
        tab.dataset.tabWired = 'true';
        tab.addEventListener('click', function () {
          activate(tab.getAttribute('aria-controls'));
        });
        tab.addEventListener('keydown', function (e) {
          var next = i;
          if (e.key === 'ArrowRight') next = (i + 1) % tabs.length;
          else if (e.key === 'ArrowLeft') next = (i - 1 + tabs.length) % tabs.length;
          else if (e.key === 'Home') next = 0;
          else if (e.key === 'End') next = tabs.length - 1;
          else return;
          e.preventDefault();
          tabs[next].focus();
          activate(tabs[next].getAttribute('aria-controls'));
        });
      });

      var initial = tabs.find(function (t) {
        return t.getAttribute('aria-selected') === 'true';
      }) || tabs[0];
      activate(initial.getAttribute('aria-controls'));
    });

    refreshScrollableRegions();
  })();

  /* 10. Deep-link section copy buttons on h2[id] or section[id] headings */
  (function initHeadingAnchors() {
    document.querySelectorAll('main h2').forEach(function (h2) {
      if (h2.querySelector('.heading-anchor')) return;
      var sec = h2.closest('section[id]');
      var id = h2.id || (sec ? sec.id : '');
      if (!id) return;

      var btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'heading-anchor';
      btn.setAttribute('aria-label', 'Copy link to section: ' + h2.textContent.trim());
      btn.setAttribute('title', 'Copy link to this section');
      btn.innerHTML = ICON_LINK;

      btn.addEventListener('click', function () {
        var url = window.location.origin + window.location.pathname + '#' + id;
        copyText(url).then(function () {
          btn.innerHTML = ICON_CHECK;
          btn.classList.add('is-copied');
          announce('Section link copied to clipboard');
          clearTimeout(btn._anchorTimer);
          btn._anchorTimer = setTimeout(function () {
            btn.innerHTML = ICON_LINK;
            btn.classList.remove('is-copied');
          }, 1800);
        }).catch(function () {
          window.location.hash = id;
        });
      });

      h2.appendChild(btn);
    });
  })();

  /* 11. Click-to-zoom lightbox for proof images (.cite-fig img) */
  (function initImageLightbox() {
    var imgs = Array.prototype.slice.call(document.querySelectorAll('.cite-fig img'));
    if (!imgs.length) return;

    var dlg = document.createElement('dialog');
    dlg.className = 'img-lightbox';
    dlg.setAttribute('aria-label', 'Full-resolution image preview');
    dlg.innerHTML =
      '<div class="img-lightbox-bar">' +
      '  <span class="img-lightbox-cap"></span>' +
      '  <button type="button" class="img-lightbox-close" aria-label="Close full-resolution preview">' + ICON_CLOSE + '</button>' +
      '</div>' +
      '<div class="img-lightbox-body"><img alt="" /></div>';
    document.body.appendChild(dlg);

    var closeBtn = dlg.querySelector('.img-lightbox-close');
    var dlgImg = dlg.querySelector('.img-lightbox-body img');
    var dlgCap = dlg.querySelector('.img-lightbox-cap');
    var lastFocus = null;

    function close() {
      if (typeof dlg.close === 'function') dlg.close();
      else {
        dlg.removeAttribute('open');
        if (lastFocus && typeof lastFocus.focus === 'function') lastFocus.focus();
      }
    }

    dlg.addEventListener('close', function () {
      if (lastFocus && typeof lastFocus.focus === 'function') lastFocus.focus();
    });
    closeBtn.addEventListener('click', close);
    dlg.addEventListener('click', function (e) {
      if (e.target === dlg) close();
    });

    imgs.forEach(function (img) {
      var wrapBtn = document.createElement('button');
      wrapBtn.type = 'button';
      wrapBtn.className = 'cite-zoom-trigger';
      wrapBtn.setAttribute('aria-label', 'View full-resolution PDF citation image');
      img.parentNode.insertBefore(wrapBtn, img);
      wrapBtn.appendChild(img);

      var badge = document.createElement('span');
      badge.className = 'cite-zoom-badge';
      badge.setAttribute('aria-hidden', 'true');
      badge.textContent = 'View full page';
      wrapBtn.appendChild(badge);

      wrapBtn.addEventListener('click', function () {
        lastFocus = wrapBtn;
        dlgImg.src = img.currentSrc || img.src;
        dlgImg.alt = img.alt;
        dlgCap.textContent = img.alt;
        if (typeof dlg.showModal === 'function') dlg.showModal();
        else dlg.setAttribute('open', '');
        closeBtn.focus();
      });
    });
  })();
})();
