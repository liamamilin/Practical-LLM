/* ==========================================================================
   LLMToys — Zero-Dependency Interactive Lab Mount Engine for Practical-LLM
   ========================================================================== */
(function (global) {
  'use strict';

  const registry = new Map();
  const mounted = new Set();

  function h(tag, attrs, ...children) {
    const el = document.createElement(tag);
    if (attrs && typeof attrs === 'object') {
      Object.keys(attrs).forEach((k) => {
        const v = attrs[k];
        if (v === undefined || v === null || v === false) return;
        if (k === 'class' || k === 'className') el.className = v;
        else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
        else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2).toLowerCase(), v);
        else if (k === 'dataset' && typeof v === 'object') Object.keys(v).forEach((dk) => { el.dataset[dk] = v[dk]; });
        else if (k === 'html') el.innerHTML = v;
        else if (k === 'checked' || k === 'disabled' || k === 'selected') el[k] = Boolean(v);
        else if (k === 'value') el.value = v;
        else el.setAttribute(k, String(v));
      });
    }
    const append = (item) => {
      if (item === undefined || item === null || item === false) return;
      if (Array.isArray(item)) item.forEach(append);
      else if (item instanceof Node) el.appendChild(item);
      else el.appendChild(document.createTextNode(String(item)));
    };
    children.forEach(append);
    return el;
  }

  function slider({ label, min = 0, max = 100, step = 1, value = 50, unit = '', onChange }) {
    const valEl = h('span', { class: 'llm-slider-val' }, `${value}${unit}`);
    const input = h('input', {
      type: 'range',
      class: 'llm-range',
      min,
      max,
      step,
      value,
      onInput: (e) => {
        const num = Number(e.target.value);
        valEl.textContent = `${num}${unit}`;
        if (onChange) onChange(num);
      },
    });
    return h(
      'div',
      { class: 'llm-control' },
      h('div', { class: 'llm-control-head' }, h('label', { class: 'llm-label' }, label), valEl),
      input
    );
  }

  function meter({ label, value = 50, max = 100, tone = 'accent', suffix = '%' }) {
    const pct = Math.max(0, Math.min(100, Math.round((value / max) * 100)));
    const valSpan = h('span', { class: 'llm-meter-val' }, `${Math.round(value * 10) / 10}${suffix}`);
    const fill = h('div', { class: `llm-meter-fill tone-${tone}`, style: { width: `${pct}%` } });
    const el = h(
      'div',
      { class: 'llm-meter' },
      h('div', { class: 'llm-meter-head' }, h('span', {}, label), valSpan),
      h('div', { class: 'llm-meter-track' }, fill)
    );
    el.update = (nextVal, nextTone, customText) => {
      const p = Math.max(0, Math.min(100, Math.round((nextVal / max) * 100)));
      valSpan.textContent = customText !== undefined ? customText : `${Math.round(nextVal * 10) / 10}${suffix}`;
      fill.style.width = `${p}%`;
      if (nextTone) fill.className = `llm-meter-fill tone-${nextTone}`;
    };
    return el;
  }

  function register(id, meta, mountFn) {
    if (!id || typeof mountFn !== 'function') {
      throw new Error(`LLMToys.register requires (id, meta, mountFn): ${id}`);
    }
    if (registry.has(id)) {
      console.warn(`[LLMToys] Duplicate lab id ignored: ${id}`);
      return;
    }
    registry.set(id, { id, meta: meta || {}, mountFn });
  }

  function mountOne(container) {
    const id = container.getAttribute('data-llm-toy');
    if (!id) return false;
    const entry = registry.get(id);
    if (!entry) {
      container.innerHTML = `<div class="llm-toy llm-toy-error"><strong>未注册的交互实验：</strong> <code>${id}</code></div>`;
      return false;
    }

    const render = () => {
      container.innerHTML = '';
      const body = h('div', { class: 'llm-toy-body' });
      const resetBtn = h('button', { type: 'button', class: 'llm-btn llm-btn-ghost llm-btn-sm', onClick: render }, '重置');
      const card = h(
        'section',
        { class: 'llm-toy', dataset: { toyId: id } },
        h(
          'header',
          { class: 'llm-toy-header' },
          h(
            'div',
            { class: 'llm-toy-title-group' },
            h('span', { class: 'llm-toy-badge' }, entry.meta.badge || '交互实验'),
            h('h4', { class: 'llm-toy-title' }, entry.meta.title || id),
            entry.meta.subtitle ? h('p', { class: 'llm-toy-subtitle' }, entry.meta.subtitle) : null
          ),
          resetBtn
        ),
        body
      );
      container.appendChild(card);
      try {
        entry.mountFn(body, { h, slider, meter, reset: render });
        mounted.add(id);
      } catch (err) {
        body.innerHTML = '';
        body.appendChild(h('div', { class: 'llm-callout tone-danger' }, `实验渲染异常 (${id}): ${err.message}`));
      }
    };

    render();
    return true;
  }

  function mountAll(root) {
    const nodes = (root || document).querySelectorAll('[data-llm-toy]');
    let count = 0;
    nodes.forEach((n) => { if (mountOne(n)) count += 1; });
    return count;
  }

  global.LLMToys = {
    version: '1.0.0',
    register,
    mountAll,
    h,
    slider,
    meter,
    list: () => Array.from(registry.keys()),
    mountedCount: () => mounted.size,
  };
})(window);
