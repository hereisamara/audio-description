const app = document.getElementById('app'), LB = { ad: 'AD', original: 'Original', noise: 'Noise' };
const el = (t, a = {}, ...c) => { const e = document.createElement(t); for (const k in a) { if (k.startsWith('on')) e.addEventListener(k.slice(2), a[k]); else if (a[k] === true) e.setAttribute(k, ''); else if (a[k] !== false && a[k] != null) e.setAttribute(k, a[k]); } e.append(...c.filter(x => x != null && x !== false)); return e; };
const fm = (t, d = 1) => { const m = Math.floor(t / 60 + 1e-9), s = (t - 60 * m).toFixed(d); return m + ':' + (s < 10 ? '0' : '') + s; };
let me, ans = {}, cleanup = () => {}, storeOk = true;
// The review material is encrypted. The reviewer's code opens their set, and the set holds a key for each clip and picture.
const imp = k => crypto.subtle.importKey('raw', k, 'AES-GCM', false, ['decrypt']), unhex = h => Uint8Array.from(h.match(/../g), x => parseInt(x, 16));
async function get(path) { const r = await fetch(path); if (!r.ok) throw new Error('load'); return new Uint8Array(await r.arrayBuffer()); }
const open = (key, b) => crypto.subtle.decrypt({ name: 'AES-GCM', iv: b.subarray(0, 12) }, key, b.subarray(12));
async function media(ref, type) { const b = await get('media/' + ref[0] + '.bin'); return URL.createObjectURL(new Blob([await open(await imp(unhex(ref[1])), b)], { type })); }
const clean = c => c.toUpperCase().replace(/[^A-Z0-9]/g, '');
async function unlock(code) {
  const c = clean(code), n = /^R([123])/.exec(c); if (!n || c.length !== 14) return null;
  const b = await get(`data/r${n[1]}.bin`), base = await crypto.subtle.importKey('raw', new TextEncoder().encode(c), 'PBKDF2', false, ['deriveKey']);
  const key = await crypto.subtle.deriveKey({ name: 'PBKDF2', hash: 'SHA-256', salt: b.subarray(0, 16), iterations: 600000 }, base, { name: 'AES-GCM', length: 256 }, false, ['decrypt']);
  try { return JSON.parse(new TextDecoder().decode(await open(key, b.subarray(16)))); } catch { return null; }
}
const skey = () => `audio-review:${me.review}:${me.reviewer}`;
const read = () => { try { return JSON.parse(localStorage.getItem(skey()) || '{}'); } catch { return {}; } };
function write() { try { localStorage.setItem(skey(), JSON.stringify({ answers: ans, finished: me.finished || null })); storeOk = true; } catch { storeOk = false; } return storeOk; }
const isDone = a => { if (!a) return false; const n = a.pieces.filter(p => p.v).length; return n === a.pieces.length || (n === 0 && a.notes.trim() !== ''); };
const doneCount = () => me.items.filter(i => isDone(ans[i.id])).length;
function status(t, c = '') { const s = document.getElementById('status'); if (s) { s.textContent = t; s.className = c; } }

function changed(id) { ans[id].at = new Date().toISOString(); write() ? status('Saved', 'ok') : status('Not saved: this browser is blocking storage', 'err'); }
addEventListener('beforeunload', e => { if (!storeOk) e.preventDefault(); });
const show = (...n) => { cleanup(); cleanup = () => {}; app.replaceChildren(...n.filter(Boolean)); scrollTo(0, 0); };

function ask(text = '') {
  const inp = el('input', { id: 'code', autocomplete: 'off', autocapitalize: 'characters', spellcheck: 'false', placeholder: 'R1-XXXX-XXXX-XXXX' }), msg = el('p', { class: 'err', role: 'alert' }, text), b = el('button', { class: 'pri' }, 'Open the review');
  const go = async e => { e.preventDefault(); b.disabled = true; msg.textContent = '';
    try { const m = await unlock(inp.value); if (m) { try { sessionStorage.setItem('audio-review-code', inp.value); } catch {} return enter(m); } msg.textContent = 'That code didn’t work. Please check it and try again.'; }
    catch { msg.textContent = 'The review did not load. Check your connection and try again.'; } b.disabled = false; };
  const f = el('form', { class: 'box', onsubmit: go }, el('label', { for: 'code' }, 'Your reviewer code'), inp, b);
  show(el('h1', {}, 'Audio review'), el('p', {}, 'This review is by invitation. Type the code you were given.'), f, msg); inp.focus();
}
function enter(m) { me = m; const o = read(); ans = o.answers || {}; me.finished = o.finished || null; write(); me.finished ? thanks() : welcome(); }
// The how-to video is 7 MB, so it loads only when someone presses play.
function howTo() {
  const urls = []; let alive = true; const img = el('img', { alt: '', width: '960', height: '579' }), label = el('span', {}, '▶ Play the video (2 min 30 s, with sound)'), msg = el('p', { class: 'err', role: 'alert' });
  const get = async (ref, type) => { const u = await media(ref, type); if (!alive) { URL.revokeObjectURL(u); throw new Error('left'); } urls.push(u); return u; };
  get(me.howto.poster, 'image/jpeg').then(u => { img.src = u; }).catch(() => {});
  const b = el('button', { class: 'video', onclick: async () => { b.disabled = true; label.textContent = 'Loading the video…'; msg.textContent = '';
    try { const v = el('video', { controls: true, playsinline: true, src: await get(me.howto.video, 'video/mp4'), 'aria-label': 'How to review one item' }); b.replaceWith(v); v.focus(); v.play().catch(() => {}); }
    catch { if (alive) { b.disabled = false; label.textContent = '▶ Play the video'; msg.textContent = 'The video did not load. Check your connection and try again.'; } } } }, img, label);
  return [el('section', {}, el('h2', {}, 'Watch: how to review one item'), b, msg), () => { alive = false; urls.forEach(u => URL.revokeObjectURL(u)); }];
}
function welcome() {
  const d = doneCount(), [video, stop] = me.howto ? howTo() : [null, () => {}];
  show(el('h1', {}, 'Who is speaking: the narrator or the original show?'),
    !storeOk && el('p', { class: 'warn' }, 'This browser is blocking storage, so your progress can’t be saved. Please use a normal window, not a private one.'),
    el('p', {}, 'These are short clips from a Thai children’s drama that has audio description (AD). In AD, a narrator describes what is on screen for people who can’t see it. Our automatic labels were unsure about these moments, so we need a person to listen.'),
    video,
    el('h2', {}, 'What to do'),
    el('ul', {}, el('li', {}, 'Play the clip. Listen to the shaded part.'), el('li', {}, 'Press ', el('b', {}, 'AD'), ' for the narrator, ', el('b', {}, 'Original'), ' for the show’s own dialogue or song, or ', el('b', {}, 'Noise'), ' if there are no real words, or the word is a repeat.'), el('li', {}, 'If the speaker changes inside the shaded part, mark the moment and label each piece.'), el('li', {}, 'If you’re okay with it, write the correct words and a short explanation.'), el('li', {}, 'At the end, the page downloads a file with your answers. Send that file to the person who invited you.')),
    el('p', {}, `You have ${me.items.length} items${d ? `, and ${d} ${d === 1 ? 'is' : 'are'} done` : ''}.`),
    el('p', {}, el('b', {}, 'You can stop and come back. '), 'Your progress is saved only in this browser, so use the same device and browser and type your code again. Clearing your browser data deletes it, and some browsers remove it after about a week, so please finish within a few days.'),
    el('div', { class: 'box' }, el('h3', {}, 'What is recorded'), el('p', {}, 'Your answers file contains your reviewer number (', el('b', {}, me.reviewer), '), your answers and notes, and when you made them. The person who invited you knows whose number it is. They use the file to compare answers and to ask you about one if needed. This page doesn’t send your answers anywhere, so nobody sees them until you send the file. The page is hosted by GitHub, which can log visits, including IP addresses.'), el('p', {}, 'The clips are for this review only. Please don’t copy or share them, or pass on your code.')),
    el('button', { class: 'pri', onclick: () => { const n = me.items.findIndex(i => !isDone(ans[i.id])); n < 0 ? finish() : item(n); } }, d ? 'Continue' : 'Start'));
  cleanup = stop;
}

function item(n) {
  const it = me.items[n], a = ans[it.id] ||= { pieces: [{ a: it.s, b: it.e, v: '' }], notes: '' };
  const end = it.off + it.dur, src = {}, au = new Audio(); let which = 'a', alive = true, stop = null, raf;
  const X = t => (t - it.off) / it.dur, bin = atob(it.pk), pk = Int8Array.from(bin, c => c.charCodeAt(0));
  const cv = el('canvas', { tabindex: '0', role: 'img', 'aria-label': 'Sound of the clip. Click to move. Left and right arrows move 0.01 seconds, Space plays, M marks a change.' }), now = el('span', { class: 'now' }, fm(it.off, 2)), cx = cv.getContext('2d');
  const at = () => it.off + (au.currentTime || 0);
  function draw() {
    const r = devicePixelRatio || 1, W = cv.width = cv.clientWidth * r, H = cv.height = 110 * r; if (!W) return;
    const band = (p, q, y, h, c) => { cx.fillStyle = c; cx.fillRect(X(p) * W, y, (X(q) - X(p)) * W, h); };
    band(it.s, it.e, 0, H, '#ffe3b3'); it.added.forEach(p => band(p[0], p[1], H * .15, H * .7, 'rgba(90,140,235,.4)')); it.orig.forEach(p => band(p[0], Math.min(p[1], end), H - 7 * r, 5 * r, '#7cc47f'));
    cx.fillStyle = '#34495e'; const m = pk.length / 2; for (let i = 0; i < m; i++) { const lo = pk[2 * i] / 127, hi = pk[2 * i + 1] / 127; cx.fillRect(i / m * W, (1 - hi) * H / 2, Math.max(1, W / m), Math.max(1, (hi - lo) * H / 2)); }
    cx.fillStyle = '#c62828'; a.pieces.slice(1).forEach(p => cx.fillRect(X(p.a) * W - r, 0, 2 * r, H));
    cx.fillStyle = '#0b3d91'; cx.fillRect(X(at()) * W - r, 0, 2 * r, H); now.textContent = fm(at(), 2);
  }
  const tick = () => { if (!alive) return; if (stop !== null && at() >= stop) { au.pause(); stop = null; } draw(); if (!au.paused) raf = requestAnimationFrame(tick); };
  const seek = t => { au.currentTime = Math.max(0, Math.min(it.dur, t - it.off)); stop = null; draw(); };
  async function use(k, t = at(), play = false) {
    try { src[k] ||= await media(it.media[k], 'audio/flac'); }
    catch { if (alive) { note.textContent = 'The clip did not load. Check your connection, then reload the page.'; } return; }
    if (!alive) return; which = k; au.src = src[k]; au.addEventListener('loadedmetadata', () => { au.currentTime = Math.max(0, t - it.off); draw(); if (play) au.play(); }, { once: true });
    bPlay.disabled = bLine.disabled = bSwap.disabled = false; bSwap.textContent = k === 'a' ? 'Hear the show without AD' : 'Back to the AD version'; bSwap.classList.toggle('on', k === 'o');
  }
  const toggle = () => { stop = null; if (au.paused) au.play(); else au.pause(); };
  const bPlay = el('button', { class: 'pri', disabled: true, onclick: toggle }, '▶ Play'), bLine = el('button', { disabled: true, onclick: () => { seek(it.s); stop = it.e; au.play(); } }, 'Play shaded part'), bSwap = el('button', { disabled: true, onclick: () => use(which === 'a' ? 'o' : 'a', at(), !au.paused) }, 'Hear the show without AD');
  const note = el('p', { class: 'err', role: 'alert' }), pieces = el('div');
  au.addEventListener('play', () => { bPlay.textContent = '❚❚ Pause'; tick(); }); au.addEventListener('pause', () => { bPlay.textContent = '▶ Play'; draw(); }); au.addEventListener('seeked', draw);
  const touch = () => { changed(it.id); drawPieces(); draw(); top.replaceChildren(...head()); };
  function mark() {
    const t = Math.round(at() * 1000) / 1000, i = a.pieces.findIndex(p => t > p.a + .02 && t < p.b - .02);
    if (i < 0) { note.textContent = 'Move to a point inside the shaded part first, then mark the change.'; return; } note.textContent = '';
    const p = a.pieces[i]; a.pieces.splice(i, 1, { a: p.a, b: t, v: p.v }, { a: t, b: p.b, v: '' }); touch();
  }
  function drawPieces() {
    pieces.replaceChildren(...a.pieces.map((p, i) => el('div', { class: 'piece' }, el('span', { class: 'tm' }, a.pieces.length > 1 ? `${fm(p.a, 2)}–${fm(p.b, 2)}` : 'The shaded part'),
      ...Object.keys(LB).map(v => el('button', { class: v + (p.v === v ? ' on' : ''), 'aria-pressed': String(p.v === v), onclick: () => { p.v = p.v === v ? '' : v; touch(); pieces.children[i].querySelector('.' + v).focus(); } }, LB[v])),
      a.pieces.length > 1 && el('button', { onclick: () => { seek(p.a); stop = p.b; au.play(); } }, 'Play'),
      i > 0 && el('button', { class: 'rm', onclick: () => { a.pieces.splice(i - 1, 2, { a: a.pieces[i - 1].a, b: p.b, v: a.pieces[i - 1].v }); touch(); } }, 'Undo this mark'))));
  }
  const head = () => [el('div', { class: 'top' }, el('b', {}, `Item ${n + 1} of ${me.items.length}`), el('span', { class: 'muted' }, `${doneCount()} done · `, el('span', { id: 'status', role: 'status' }, storeOk ? 'Saved' : 'Not saved'))), el('progress', { max: me.items.length, value: doneCount(), 'aria-label': 'Items done' })];
  const top = el('div', {}, ...head()), row = r => el('tr', {}, el('th', {}, r[0]), el('td', {}, r[1]), el('td', { class: 't' }, `${fm(r[2])}–${fm(r[3])}`), el('td', { lang: 'th' }, r[4]));
  const B = it.near.filter(r => r[0] === 'Before'), O = it.near.filter(r => r[0] !== 'Before');
  const ta = el('textarea', { rows: '4', maxlength: '5000', id: 'notes' }); ta.value = a.notes; ta.addEventListener('input', () => { a.notes = ta.value; changed(it.id); });
  ta.addEventListener('change', () => top.replaceChildren(...head()));
  const shots = [0, 1, 2].map(k => { const g = el('img', { width: '400', height: '225', alt: ['Start', 'Middle', 'End'][k] + ' of this part' }); media(it.media[k], 'image/jpeg').then(u => { if (alive) { src['i' + k] = u; g.src = u; } else URL.revokeObjectURL(u); }).catch(() => {}); return g; });
  show(top, el('h1', {}, `Episode ${it.ep}, ${fm(it.s)}–${fm(it.e)}`),
    !it.text && el('p', { class: 'warn' }, 'Something was added here in the AD version, but some or all of it was not written down. Please listen, and type the narrator’s words below if you hear any.'),
    el('div', { class: 'shots' }, ...shots),
    cv, el('div', { class: 'key' }, el('span', { class: 'k1' }, 'the part to judge'), el('span', { class: 'k2' }, 'sound added in the AD version'), el('span', { class: 'k3' }, 'words in the original'), el('span', { class: 'k4' }, 'your marks')),
    el('div', { class: 'ctl' }, bPlay, bLine, bSwap, now, ...[-1, -.1, .1, 1].map(s => el('button', { onclick: () => seek(at() + s), 'aria-label': `Move ${s} seconds` }, (s > 0 ? '+' : '−') + Math.abs(s)))),
    el('h2', {}, 'Who is speaking in the shaded part?'), pieces, el('div', { class: 'ctl' }, el('button', { class: 'mk', onclick: mark }, 'The speaker changes here'), el('span', { class: 'muted' }, 'Only if it changes. Move to the moment first.')), note,
    el('h2', {}, el('label', { for: 'notes' }, 'Correct words and notes (optional)')), el('p', { class: 'muted' }, 'If you’re okay with it, please write a little more to explain: the correct words, what you heard, or why you chose this. If you can’t tell, leave the buttons empty and say so here.'), ta,
    el('h2', {}, 'What the automatic transcript says'), el('div', { class: 'scroll' }, el('table', { class: 'lines' }, el('tbody', {}, ...B.map(row), el('tr', { class: 'me' }, el('th', {}, 'This part'), el('td', {}, '?'), el('td', { class: 't' }, `${fm(it.s)}–${fm(it.e)}`), el('td', { lang: 'th' }, it.text || '(nothing written down)', it.en ? el('div', { class: 'en', lang: 'en' }, it.en) : null)), ...O.map(row)))),
    el('h3', {}, 'The show without AD says'), it.orig.length ? el('ul', { lang: 'th' }, ...it.orig.map(o => el('li', {}, `${fm(o[0])} ${o[2]}`))) : el('p', { class: 'muted' }, 'No words were found here.'),
    el('p', { class: 'muted' }, 'Both are automatic and contain mistakes, so trust your ears. In the English, ‖ marks a possible change of speaker and [brackets] mark likely mistakes.'),
    el('div', { class: 'nav' }, el('button', { onclick: () => n ? item(n - 1) : welcome() }, '← Back'), el('button', { class: 'pri', onclick: () => n + 1 < me.items.length ? item(n + 1) : finish() }, n + 1 < me.items.length ? 'Next →' : 'Go to the last step →')));
  cv.addEventListener('click', e => { const r = cv.getBoundingClientRect(); seek(it.off + (e.clientX - r.left) / r.width * it.dur); });
  cv.addEventListener('keydown', e => { const k = e.key; if (k === 'ArrowLeft') seek(at() - .01); else if (k === 'ArrowRight') seek(at() + .01); else if (k === ' ') toggle(); else if (k.toLowerCase() === 'm') mark(); else return; e.preventDefault(); });
  addEventListener('resize', draw); cleanup = () => { alive = false; au.pause(); cancelAnimationFrame(raf); removeEventListener('resize', draw); Object.values(src).forEach(u => URL.revokeObjectURL(u)); };
  drawPieces(); draw(); use('a', it.off);
}

const payload = () => JSON.stringify({ review: me.review, reviewer: me.reviewer, finished_at: me.finished, answers: Object.fromEntries(me.items.map(i => [i.id, { ...ans[i.id], done: isDone(ans[i.id]) }])) }, null, 1);
function download() { const u = URL.createObjectURL(new Blob([payload()], { type: 'application/json' })), a = el('a', { href: u, download: `review_answers_${me.reviewer}.json` }); document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(u), 60000); }
function finish() {
  const left = me.items.filter(i => !isDone(ans[i.id])).length;
  show(el('h1', {}, left ? `${left} ${left === 1 ? 'item is' : 'items are'} still open` : 'All items are answered'),
    el('p', {}, left ? 'Pick an item without a tick to answer it. If you can’t tell who is speaking, a short note is enough.' : 'You can go back to any item to change it. When you’re happy with your answers, press the button. It downloads your answers file.'),
    el('div', { class: 'dots' }, ...me.items.map((i, k) => { const d = isDone(ans[i.id]); return el('button', { class: d ? 'd' : '', 'aria-label': `Item ${k + 1}, ${d ? 'done' : 'open'}`, onclick: () => item(k) }, (k + 1) + (d ? ' ✓' : '')); })),
    el('div', { class: 'nav' }, el('button', { onclick: () => item(me.items.length - 1) }, '← Back'), el('button', { class: 'pri', disabled: left > 0, onclick: () => { me.finished = new Date().toISOString(); write(); download(); thanks(); } }, 'I’ve finished all items')));
}
function thanks() {
  const msg = el('p', { role: 'status' });
  show(el('h1', {}, 'One last step: send your file'), el('p', {}, 'Your answers were downloaded as ', el('b', {}, `review_answers_${me.reviewer}.json`), '. Please send that file to the person who invited you. Check your Downloads folder if you can’t see it. Thank you!'),
    el('div', { class: 'ctl' }, el('button', { class: 'pri', onclick: download }, 'Download again'), el('button', { onclick: async () => { try { await navigator.clipboard.writeText(payload()); msg.textContent = 'Copied. You can paste your answers into a message instead.'; } catch { msg.textContent = 'Copying didn’t work here. Please use the download.'; } } }, 'Copy answers instead'), el('button', { onclick: () => { me.finished = null; write(); finish(); } }, 'Change my answers')), msg);
}
let code = null; try { code = sessionStorage.getItem('audio-review-code'); } catch {}
if (!globalThis.crypto?.subtle) show(el('h1', {}, 'This browser can’t open the review'), el('p', {}, 'Please open the https link in an up-to-date browser.'));
else if (code) { try { const m = await unlock(code); m ? enter(m) : ask(); } catch { ask(); } } else ask();
