// Facial in three languages: Portuguese (the language the app is written in), English and Simplified Chinese.
//
// The page and the server keep speaking Portuguese; this module translates what reaches the screen. It watches the
// document and, for every piece of text (a text node, a sentence with <b> inside, a title or placeholder), looks the
// Portuguese up in lang/strings.js. A row there is [português, english, 中文]; a row whose Portuguese has {0}, {#1}…
// is a pattern: {0} is any text (translated in turn), {#1} a number. What has no row stays in Portuguese.
//
// The choice lives in Configurações (settings.json, key "language") and in localStorage so the page opens already
// in the right language. With no choice made, the browser's language decides.
import {ROWS} from './lang/strings.js';

export const LANGS = {pt: 'Português', en: 'English', zh: '简体中文'};
const COL = {en: 1, zh: 2};
const HTML_LANG = {pt: 'pt-BR', en: 'en', zh: 'zh-CN'};
const INLINE = new Set(['B', 'I', 'EM', 'STRONG', 'CODE', 'KBD', 'U', 'BR']);
const SKIP = new Set(['SCRIPT', 'STYLE', 'CANVAS', 'SVG', 'VIDEO', 'TEXTAREA', 'NOSCRIPT']);
const ATTRS = ['title', 'placeholder', 'aria-label', 'alt'];
const KEY = 'facial.lang';

let lang = 'pt';
const tables = {};                                         // lang -> {exact: Map, patterns: []}
const cache = new Map();
const listeners = new Set();

const squash = (s) => s.replace(/\s+/g, ' ').trim();
const escRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const escHtml = (s) => s.replace(/[&<>]/g, (c) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'}[c]));

function build(which) {
  const col = COL[which], exact = new Map(), patterns = [];
  for (const row of ROWS) {
    const pt = squash(row[0]), out = row[col];
    if (out == null) continue;
    if (!/\{[#=]?\d+\}/.test(pt)) { exact.set(pt, out); continue; }
    const kinds = [];
    let literal = 0;
    const re = pt.split(/(\{[#=]?\d+\})/).map((part) => {
      const m = /^\{([#=]?)(\d+)\}$/.exec(part);
      if (!m) { literal += part.length; return escRe(part); }
      kinds.push({index: Number(m[2]), kind: m[1]});
      return m[1] === '#' ? '([-+]?\\d[\\d.,:]*)' : '(.*?)';
    }).join('');
    patterns.push({re: new RegExp(`^${re}$`), kinds, out, literal});
  }
  patterns.sort((a, b) => b.literal - a.literal);          // the most specific pattern first
  return {exact, patterns};
}

// The translation of one piece of Portuguese, or null when there is none. `html` says the text is serialised HTML
// (a sentence with <b> in it): what the patterns capture is then put back as it is.
function lookup(text, html = false) {
  const table = tables[lang];
  if (!table) return null;
  const src = squash(text);
  if (!src || !/[A-Za-zÀ-ÿ]/.test(src)) return null;
  const hit = table.exact.get(src);
  if (hit !== undefined) return hit;
  const ck = (html ? 'h' : 't') + src;
  if (cache.has(ck)) return cache.get(ck);
  let out = null;
  for (const p of table.patterns) {
    const m = p.re.exec(src);
    if (!m) continue;
    out = p.out.replace(/\{(\d+)\}/g, (_, i) => {
      const at = p.kinds.findIndex((k) => k.index === Number(i));
      if (at < 0) return '';
      const got = m[at + 1];
      if (p.kinds[at].kind || (html && /[<&]/.test(got))) return got;
      return lookup(got, html) ?? got;
    });
    break;
  }
  if (out === null) out = html ? htmlPieces(src) : pieces(src);
  if (cache.size > 4000) cache.clear();
  cache.set(ck, out);
  return out;
}

// Text the page glued together ("A · B", two sentences in a row): translate the parts that have a row.
function pieces(src) {
  for (const sep of [' · ', ' — ', '\n']) {
    if (!src.includes(sep)) continue;
    const parts = src.split(sep), done = parts.map((p) => lookup(p));
    if (done.some((d) => d !== null)) return done.map((d, i) => d ?? parts[i]).join(sep);
  }
  const sentences = src.match(/[^.!?…]+[.!?…]+(?=\s|$)|[^.!?…]+$/g);
  if (sentences && sentences.length > 1) {
    const done = sentences.map((s) => lookup(s.trim()));
    if (done.some((d) => d !== null)) return done.map((d, i) => d ?? sentences[i].trim()).join(lang === 'zh' ? '' : ' ');
  }
  const m = /^(.*?)([.:…!?]+)$/.exec(src);                 // "Carregando…" when the row is "Carregando"
  if (m && m[1]) {
    const bare = lookup(m[1]);
    if (bare !== null) return bare + m[2];
  }
  return null;
}

// The same for a paragraph with <b> in it: sentence by sentence.
function htmlPieces(src) {
  const sentences = src.split(/(?<=[.!?…](?:<\/\w+>)?)\s+/);
  if (sentences.length < 2) return null;
  const done = sentences.map((s) => lookup(s, true) ?? (/[<&]/.test(s) ? null : lookup(s)));
  if (!done.some((d) => d !== null)) return null;
  return done.map((d, i) => d ?? sentences[i]).join(lang === 'zh' ? '' : ' ');
}

/** The text in the current language (Portuguese when there is no translation). For alerts and canvas text. */
export function t(text) {
  if (lang === 'pt' || text == null) return text;
  return lookup(String(text)) ?? text;
}

// ---- the document ----

function richLeaf(el) {
  let texts = 0, tags = 0;
  for (const c of el.childNodes) {
    if (c.nodeType === 3) { if (c.data.trim()) texts++; continue; }
    if (c.nodeType !== 1 || !INLINE.has(c.tagName) || c.attributes.length || c.children.length) return false;
    tags++;
  }
  return texts > 0 && tags > 0;
}

function serialise(el) {
  let s = '';
  for (const c of el.childNodes) {
    if (c.nodeType === 3) s += escHtml(c.data);
    else if (c.tagName === 'BR') s += '<br>';
    else { const tag = c.tagName.toLowerCase(); s += `<${tag}>${escHtml(c.textContent)}</${tag}>`; }
  }
  return squash(s);
}

function doText(node) {
  const mark = node.__i18n;
  if (mark && mark.out === node.data) return;              // ours, untouched since
  const src = node.data, out = lookup(src);
  if (out === null) { node.__i18n = undefined; return; }
  const lead = /^\s*/.exec(src)[0], tail = /\s*$/.exec(src)[0];
  const text = lead + out + tail;
  node.__i18n = {src, out: text};
  node.data = text;
}

function doRich(el) {
  const mark = el.__i18n;
  if (mark && mark.out === el.innerHTML) return true;
  const out = lookup(serialise(el), true);
  if (out === null) { el.__i18n = undefined; return false; }
  const src = el.innerHTML;
  el.innerHTML = out;
  el.__i18n = {src, out: el.innerHTML};
  return true;
}

function doAttrs(el) {
  for (const name of ATTRS) {
    if (!el.hasAttribute(name)) continue;
    const marks = el.__i18nAttrs || (el.__i18nAttrs = {}), now = el.getAttribute(name);
    if (marks[name] && marks[name].out === now) continue;
    const out = lookup(now);
    if (out === null) { marks[name] = undefined; continue; }
    marks[name] = {src: now, out};
    el.setAttribute(name, out);
  }
}

function walk(node) {
  if (node.nodeType === 3) { doText(node); return; }
  if (node.nodeType !== 1 || node.dataset?.i18n === 'off') return;
  doAttrs(node);
  if (SKIP.has(node.tagName.toUpperCase())) return;
  if (richLeaf(node) && doRich(node)) return;
  for (const c of [...node.childNodes]) walk(c);
}

// Put the Portuguese back wherever our translation is still on the page.
function restore(node) {
  if (node.nodeType === 3) {
    if (node.__i18n && node.__i18n.out === node.data) node.data = node.__i18n.src;
    node.__i18n = undefined;
    return;
  }
  if (node.nodeType !== 1) return;
  if (node.__i18nAttrs) {
    for (const [name, m] of Object.entries(node.__i18nAttrs)) if (m && node.getAttribute(name) === m.out) node.setAttribute(name, m.src);
    node.__i18nAttrs = undefined;
  }
  if (node.__i18n) {
    if (node.__i18n.out === node.innerHTML) node.innerHTML = node.__i18n.src;
    node.__i18n = undefined;
  }
  for (const c of node.childNodes) restore(c);
}

let observer = null;
function watch() {
  if (observer) return;
  observer = new MutationObserver((records) => {
    if (lang === 'pt') return;
    const seen = new Set();
    for (const r of records) {
      const target = r.type === 'characterData' ? (r.target.parentNode || r.target) : r.target;
      if (!target || seen.has(target) || !target.isConnected) continue;
      seen.add(target);
      let off = false;                                     // inside a part the app asked us to leave alone?
      for (let p = target.nodeType === 1 ? target : target.parentNode; p && p.nodeType === 1; p = p.parentNode) {
        if (SKIP.has(p.tagName.toUpperCase()) || p.dataset?.i18n === 'off') { off = true; break; }
      }
      if (!off) walk(target);
    }
  });
  observer.observe(document.documentElement, {subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ATTRS});
}

export function getLang() { return lang; }

/** Switches the page to `next` ('pt' | 'en' | 'zh'), now, and remembers it in this browser. */
export function setLang(next, remember = true) {
  if (!LANGS[next]) next = 'pt';
  if (remember) { try { localStorage.setItem(KEY, next); } catch { /* private mode */ } }
  if (next !== lang) {
    restore(document.documentElement);
    lang = next;
    cache.clear();
    if (lang !== 'pt' && !tables[lang]) tables[lang] = build(lang);
  }
  document.documentElement.lang = HTML_LANG[lang];
  if (lang !== 'pt') { walk(document.documentElement); watch(); }
  document.documentElement.classList.remove('i18n-wait');
  for (const fn of listeners) fn(lang);
}

export function onLang(fn) { listeners.add(fn); }

/** The language the browser asks for, when the person has not chosen one. */
export function browserLang() {
  const n = (navigator.language || 'pt').toLowerCase();
  return n.startsWith('pt') ? 'pt' : n.startsWith('zh') ? 'zh' : 'en';
}

function start() {
  let saved = null;
  try { saved = localStorage.getItem(KEY); } catch { /* private mode */ }
  setLang(LANGS[saved] ? saved : browserLang(), false);
  for (const name of ['alert', 'confirm', 'prompt']) {     // the browser's own boxes speak the language too
    const native = window[name].bind(window);
    window[name] = (message, ...rest) => native(t(message), ...rest);
  }
}

start();
window.facialLang = {get: getLang, set: setLang, t, LANGS};
export const _internals = {richLeaf, serialise, SKIP, ATTRS};
