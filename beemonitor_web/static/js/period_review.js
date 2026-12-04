// Review (memory/62 §4b, 84): one day of one unit or site, in one player that
// moves from clip to clip: its events one after another, and its trips.
//
// The page carries them as JSON (#period-data): clips (each with its offset,
// frame rate, overlay, stream and review URLs and events) and the trips.
(function () {
  'use strict';
  var root = document.getElementById('period-review');
  var dataEl = document.getElementById('period-data');
  if (!root || !dataEl) return;
  var P = JSON.parse(dataEl.textContent);
  var $ = function (sel, el) { return (el || root).querySelector(sel); };
  var $$ = function (sel, el) { return Array.prototype.slice.call((el || root).querySelectorAll(sel)); };
  var COLORS = {exit: '#0369a1', enter: '#b45309', stay: '#6d28d9'};

  var video = $('[data-pr-video]'), canvas = $('[data-pr-canvas]');
  var status = $('[data-pr-status]');
  var ov = window.TrackOverlay ? TrackOverlay(video, canvas) : null;
  // What the player draws, as on the clip page.
  $$('[data-pr-opt]').forEach(function (box) {
    box.addEventListener('change', function () {
      var o = {}; o[box.getAttribute('data-pr-opt')] = box.checked;
      if (ov) ov.set(o);
    });
  });
  var cur = -1;                 // index of the loaded clip
  var pendingFrame = null;      // frame to seek to once the clip has loaded

  function tube(ref) { return String(ref || '').replace(/^reference_/, ''); }
  function clock(iso) { return (iso || '').replace('T', ' ').slice(0, 19); }
  function csrf() { var el = $('[name=csrfmiddlewaretoken]'); return el ? el.value : ''; }
  function post(url, body) {
    return fetch(url, {method: 'POST', credentials: 'same-origin',
      headers: {'Content-Type': 'application/json', 'X-CSRFToken': csrf()},
      body: JSON.stringify(body)}).then(function (r) { return r.json(); })
      .then(function (d) { if (!d.ok) throw new Error(d.error || 'Could not save'); return d; });
  }

  // A trip's call, whoever made it: what review resumes by.
  var TRIP_CALL = {accepted: 'same bee', rejected: 'not this pair'};
  function tripCall(t) {
    if (t.mine) return t.mine.verdict;
    return t.accepted ? 'accepted' : t.rejected ? 'rejected' : '';
  }

  // One list: the trips of the reviewed events, rejected out and added in
  // (memory/79). The pipeline's own trips are scored against the Yes answers.
  // A trip's type (memory/78): a reviewer's, else the one from the tracks.
  var kind = 'all';
  function tripType(t) { return t.type_set || t.auto_type; }
  // Whose call to show: '*' anyone, '' nobody's yet, else a reviewer's name.
  var who = '*';
  function reviewer(t) { return t.mine ? t.mine.by : ''; }
  function ofKind(t, name) { return name === 'all' || tripType(t) === name; }
  function ofWho(t) { return who === '*' || reviewer(t) === who; }
  function shownTrips() {
    return P.trips.filter(function (t) { return ofKind(t, kind) && ofWho(t); });
  }

  function findEvent(ref) {
    var c = P.clips[ref.clip];
    if (!c) return null;
    var same = function (e) { return e.key === ref.key; };
    return c.events.filter(same)[0] || (c.added || []).filter(same)[0];
  }

  function paintProgress() {
    var el = $('[data-pr-progress]');
    if (typeof mode !== 'undefined' && mode === 'interactions') {
      var ins = allInteractions(), inDone = ins.filter(function (it) { return it.x.call; }).length;
      el.textContent = ins.length + ' interactions · ' + inDone + ' reviewed · ' + (ins.length - inDone) + ' to go';
      return;
    }
    if (typeof mode !== 'undefined' && mode === 'events') {
      var evs = shownEvents(), evDone = evs.filter(function (x) { return eventCall(x.e); }).length;
      el.textContent = (P.tube ? P.tube_label + ' · ' : '') + evs.length + ' events · ' + evDone + ' reviewed · ' + (evs.length - evDone) + ' to go';
      return;
    }
    var shown = shownTrips(), tripsDone = shown.filter(tripCall).length;
    el.textContent = shown.length + ' trips · ' + tripsDone + ' reviewed · ' +
      (shown.length - tripsDone) + ' to go';
  }

  // ── The player ───────────────────────────────────────────────────────────
  function loadClip(ci, frame, play) {
    var c = P.clips[ci];
    if (!c || !ov) return Promise.resolve();
    if (ci === cur) {
      if (frame != null) ov.seekFrame(frame);
      if (play) video.play();
      return Promise.resolve();
    }
    cur = ci;
    pendingFrame = frame;
    $('[data-pr-clip]').textContent = c.title + ' · ' + clock(c.start);
    video.src = c.stream_url;
    status.textContent = 'Loading ' + c.title + '…';
    return ov.load(c.overlay_url).then(function () {
      status.textContent = '';
      if (play) { var p = video.play(); if (p && p.catch) p.catch(function () {}); }
    }).catch(function () { status.textContent = 'Could not load the tracks of ' + c.title + '.'; });
  }
  video.addEventListener('loadedmetadata', function () {
    if (pendingFrame != null && ov) { ov.seekFrame(pendingFrame); pendingFrame = null; }
  });
  // At the end of a clip, the next one.
  video.addEventListener('ended', function () {
    if (tp.on) { tp.k++; tpStart(); return; }
    if (trip.on || cur + 1 >= P.clips.length) return;
    loadClip(cur + 1, 0, true);
  });
  if (ov) ov.onFrame(function (info) {
    if (trip.on) tripHead();
    if (tp.on) {
      var sg = tp.segs[tp.k];
      if (sg && sg.c === cur && info.frame >= sg.to) { tp.k++; tpStart(); }
    }
  });

  // Playback speed in trip review. Set as the default too: a new clip's video
  // starts at the default, and a trip runs across clips.
  var SPEEDS = [0.25, 0.5, 1, 2, 4, 8, 16];
  var speed = 1;
  try { speed = Number(localStorage.getItem('pr-speed')) || 1; } catch (e) {}
  if (SPEEDS.indexOf(speed) < 0) speed = 1;
  function applySpeed(rate) {
    try { video.defaultPlaybackRate = rate; video.playbackRate = rate; } catch (e) {}
  }
  function paintSpeed() {
    $$('[data-pr-speed]').forEach(function (b) {
      var on = Number(b.getAttribute('data-pr-speed')) === speed;
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
      b.classList.toggle('bg-amber-700', on);
      b.classList.toggle('text-white', on);
      b.classList.toggle('bg-white', !on);
    });
  }
  var speedBox = $('[data-pr-speeds]');
  if (speedBox) {
    SPEEDS.forEach(function (rate) {
      var b = document.createElement('button');
      b.type = 'button';
      b.className = 'h-10 min-w-[44px] px-2 rounded border border-gray-300 bg-white hover:bg-gray-50 text-[13px]';
      b.setAttribute('data-pr-speed', rate);
      b.textContent = rate + '×';
      b.addEventListener('click', function () {
        speed = rate;
        try { localStorage.setItem('pr-speed', rate); } catch (e) {}
        applySpeed(rate);
        paintSpeed();
      });
      speedBox.appendChild(b);
    });
    paintSpeed();
  }

  // ── Trip review ──────────────────────────────────────────────────────────
  var trip = {on: false, i: 0, list: []};
  var sides = {};
  ['A', 'B'].forEach(function (k) {
    var box = $('[data-pr-side-' + k + ']');
    if (box) sides[k] = {box: box};
  });
  // Who left and who came back: the track, its species and marker, a few crops.
  function showSide(k, ref, e, chip) {
    var s = sides[k], c = P.clips[ref.clip];
    if (!s) return;
    var chipEl = $('[data-pr-trip-chip]', s.box);
    chipEl.textContent = chip + ' ' + tube(e.reference) + ' · ' + clock(e.clock).slice(11);
    chipEl.style.background = COLORS[e.action] || '#374151';
    $('[data-pr-trip-who]', s.box).textContent = 'Clip ' + clock(c.start).slice(11, 16) +
      (e.by ? ' · added by ' + e.by : '') + (e.track_id ? ' · track ' + e.track_id : '') +
      (e.species ? ' · ' + e.species + (e.species_confidence !== '' ? ' ' + Number(e.species_confidence).toFixed(2) : '') : '') +
      (e.by ? '' : e.marker ? ' · marker ' + e.marker : ' · no marker');
    var crops = $('[data-pr-trip-crops]', s.box);
    crops.innerHTML = '';
    crops.setAttribute('data-for', e.key);
    crops.setAttribute('data-label', chip + ' ' + tube(e.reference) + ' · track ' + e.track_id +
      (e.species ? ' · ' + e.species : ''));
    if (!e.track_id) return;
    fetch(c.crops_url.replace(/\/0\/crops\.json(?=\?|$)/, '/' + e.track_id + '/crops.json'), {credentials: 'same-origin'})
      .then(function (r) { return r.ok ? r.json() : {crops: []}; })
      .then(function (d) {
        // Moved on to another trip while these loaded.
        if (crops.getAttribute('data-for') !== e.key) return;
        (d.crops || []).forEach(function (cr) {
          var a = document.createElement('a');
          a.href = cr.url; a.className = 'shrink-0';
          a.setAttribute('data-crop', '');
          if (cr.frame != null) a.title = 'frame ' + cr.frame;
          var img = document.createElement('img');
          img.src = cr.url; img.alt = 'track ' + e.track_id; img.loading = 'lazy';
          img.className = 'w-12 h-12 object-contain bg-gray-50 rounded border border-gray-200 hover:border-amber-400';
          a.appendChild(img);
          crops.appendChild(a);
        });
      }).catch(function () {});
  }

  // ── Trip playback (memory/62): the trip plays in the one player above —
  // 2 s either side of the exit, then of the entry, or the whole trip between
  // them across clips (gaps with no recording are skipped).
  var PAD = 2;
  var tp = {segs: [], k: 0, on: false, a: null, b: null};
  function segsBetween(t0, t1, focus) {
    var out = [];
    P.clips.forEach(function (c, ci) {
      var lo = Math.max(t0, c.offset), hi = Math.min(t1, c.offset + (c.duration || 0));
      if (hi > lo) out.push({c: ci, from: Math.round((lo - c.offset) * c.fps),
                             to: Math.round((hi - c.offset) * c.fps), focus: focus});
    });
    return out;
  }
  function tripPlay(mode) {
    var a = tp.a, b = tp.b;
    if (!a || !b) return;
    var exitSegs = segsBetween(a.t - PAD, a.t + PAD, a.track_id);
    var entrySegs = segsBetween(b.t - PAD, b.t + PAD, b.track_id);
    tp.mode = mode;
    tp.segs = mode === 'exit' ? exitSegs : mode === 'entry' ? entrySegs
      : mode === 'whole' ? segsBetween(a.t - PAD, b.t + PAD, null) : exitSegs.concat(entrySegs);
    tp.k = 0; tp.on = true;
    tpStart();
  }
  var TP_LABEL = {exit: 'the exit', entry: 'the entry', whole: 'the whole trip', moments: 'the exit, then the entry'};
  function tpStart() {
    var sg = tp.segs[tp.k];
    var now = $('[data-pr-trip-now]');
    if (!sg) {
      tp.on = false; video.pause();
      if (now) now.textContent = 'Played ' + TP_LABEL[tp.mode] + '. Vote, or play it again.';
      return;
    }
    if (now) now.textContent = 'Playing ' + TP_LABEL[tp.mode] + ' · clip ' + clock(P.clips[sg.c].start).slice(11, 16);
    loadClip(sg.c, sg.from, true).then(function () {
      if (ov) ov.focus(sg.focus != null && sg.focus !== '' ? Number(sg.focus) : null);
    });
  }
  function renderTripBar() {
    var bar = $('[data-pr-trip-bar]');
    if (!bar || !tp.a || !tp.b) return;
    var t0 = tp.a.t - PAD, t1 = tp.b.t + PAD, span = (t1 - t0) || 1;
    var at = function (t) { return Math.max(0, Math.min(100, 100 * (t - t0) / span)) + '%'; };
    bar.innerHTML = '';
    bar.style.background = 'repeating-linear-gradient(135deg, var(--bm-stripe-a, #f3f4f6) 0 6px, var(--bm-stripe-b, #e5e7eb) 6px 8px)';
    P.clips.forEach(function (c) {
      var lo = Math.max(t0, c.offset), hi = Math.min(t1, c.offset + (c.duration || 0));
      if (hi <= lo) return;
      var r = document.createElement('div');
      r.className = 'absolute top-0 h-full bg-gray-300 rounded-sm pointer-events-none';
      r.style.left = at(lo); r.style.width = (100 * (hi - lo) / span) + '%';
      bar.appendChild(r);
    });
    [[tp.a, 'exit'], [tp.b, 'enter']].forEach(function (p) {
      var m = document.createElement('div');
      m.className = 'absolute top-0 h-full w-1 rounded-sm pointer-events-none';
      m.style.left = at(p[0].t); m.style.background = COLORS[p[1]];
      bar.appendChild(m);
    });
    var head = document.createElement('div');
    head.setAttribute('data-pr-trip-head', '');
    head.className = 'absolute -top-0.5 -bottom-0.5 w-0.5 bg-gray-900 pointer-events-none';
    bar.appendChild(head);
    $('[data-pr-trip-bar-from]').textContent = clock(tp.a.clock).slice(11, 19) + ' exit';
    $('[data-pr-trip-bar-to]').textContent = 'entry ' + clock(tp.b.clock).slice(11, 19);
    bar.onclick = function (ev) {
      var r = bar.getBoundingClientRect();
      var t = t0 + span * Math.min(1, Math.max(0, (ev.clientX - r.left) / r.width));
      for (var ci = 0; ci < P.clips.length; ci++) {
        var c = P.clips[ci];
        if (t >= c.offset && t < c.offset + (c.duration || 0)) {
          tp.on = false;
          loadClip(ci, Math.round((t - c.offset) * c.fps), false);
          $('[data-pr-trip-now]').textContent = 'At ' + clock(c.start).slice(11, 16) + ' clip — press play to watch on.';
          return;
        }
      }
      $('[data-pr-trip-now]').textContent = 'No recording at that moment.';
    };
  }
  function tripHead() {
    var head = $('[data-pr-trip-head]');
    if (!head || !tp.a || !tp.b || cur < 0) return;
    var c = P.clips[cur], t0 = tp.a.t - PAD, span = (tp.b.t + PAD - t0) || 1;
    var t = c.offset + video.currentTime;
    head.style.left = Math.max(0, Math.min(100, 100 * (t - t0) / span)) + '%';
  }

  function tripLength(sec) {
    if (sec < 60) return Math.round(sec) + ' s';
    var min = Math.round(sec / 60);
    return min < 60 ? min + ' min' : Math.floor(min / 60) + ' h ' + (min % 60) + ' min';
  }

  // ``still``: show the trip without playing it, as the page opens (a browser
  // won't start a video nobody asked for).
  function tripGo(i, still) {
    var panel = $('[data-pr-trip]');
    trip.i = i;
    var t = trip.list[i], a = findEvent(t.exit), b = findEvent(t.entry);
    paintNote(t);
    $('[data-pr-trip-title]').textContent = 'Tube ' + tube(t.reference) + ' · out ' + clock(a.clock).slice(11) +
      ' → back ' + clock(b.clock).slice(11);
    $('[data-pr-trip-where]').textContent = tripLength(t.gap_sec) + ' out · trip ' + (i + 1) + ' of ' +
      trip.list.length + (t.same_marker ? ' · same marker' : '');
    var call = tripCall(t), callEl = $('[data-pr-trip-call]');
    callEl.hidden = !call;
    callEl.textContent = call ? 'Already reviewed: ' + TRIP_CALL[call] +
      (t.mine && t.mine.by ? ' (' + t.mine.by + ')' : '') + '.' +
      ' Vote again to change it.' : '';
    $('[data-pr-trip-first]').disabled = i === 0;
    $('[data-pr-trip-to]').value = i + 1;
    $('[data-pr-trip-to]').max = trip.list.length;
    $('[data-pr-trip-back]').disabled = i === 0;
    $('[data-pr-trip-next]').disabled = i + 1 >= trip.list.length;
    $('[data-pr-trip-open]').disabled = nextOpen() < 0 && !(P.tube && P.next_day_url);
    paintType(t);
    showSide('A', t.exit, a, 'EXIT');
    showSide('B', t.entry, b, 'ENTER');
    panel.hidden = false;
    tp.a = a; tp.b = b;
    renderTripBar();
    if (still) {
      var at = segsBetween(a.t - PAD, a.t + PAD, null)[0];
      tp.on = false;
      $('[data-pr-trip-now]').textContent = 'Press P to play the exit, then the entry.';
      if (at) loadClip(at.c, at.from, false);
    } else {
      tripPlay('moments');
    }
  }
  // The next trip nobody has called, from here on and round to the top; -1
  // with none but this one.
  function nextOpen() {
    var n = trip.list.length;
    for (var step = 1; step < n; step++) {
      var i = (trip.i + step) % n;
      if (!tripCall(trip.list[i])) return i;
    }
    return -1;
  }
  // After a vote, on to the next trip in the list, called or not; from the
  // last, round to any passed over.
  function tripNext() {
    if (trip.i + 1 < trip.list.length) { tripGo(trip.i + 1); return; }
    var i = trip.list.findIndex(function (t) { return !tripCall(t); });
    if (i >= 0) { tripGo(i); return; }
    tripGo(trip.i, true);
    $('[data-pr-trip-now]').textContent = 'Every suggested trip here has been reviewed.';
  }
  function tripVote(t, entry, verdict, reason, relinked) {
    var exitClip = P.clips[t.exit.clip];
    return post(P.trip_url, {
      exit_job: exitClip.job, exit_run: exitClip.run, exit_key: t.exit.key,
      entry_job: entry ? P.clips[entry.clip].job : null, entry_run: entry ? P.clips[entry.clip].run : null,
      entry_key: entry ? entry.key : '',
      verdict: verdict, reason: reason || '', relinked: !!relinked,
      trip_type: t.type_set || ''
    }).then(function (d) {
      // One call per trip (memory/74): this one replaces anyone else's.
      t.mine = d.verdict ? {verdict: d.verdict, entry_key: entry ? entry.key : '', reason: (reason || '').trim(),
                            by: 'you'} : null;
      t.accepted = d.verdict === 'accepted' ? 1 : 0;
      t.rejected = d.verdict === 'rejected' ? 1 : 0;
      paintKinds();
      paintProgress();
    }).catch(function (err) { status.textContent = String(err.message || err); });
  }
  // The trip's note, in the reviewer's own words: it goes with the Yes or No,
  // and on a called trip with a type change or Save note.
  var rejecting = false;
  function paintNote(t) {
    rejecting = false;
    $('[data-pr-trip-note]').value = (t.mine && t.mine.reason) || '';
    $('[data-pr-note-label]').textContent = 'Note (optional)';
    $('[data-pr-note-save]').textContent = 'Save note';
    $('[data-pr-note-save]').hidden = !t.mine;
  }
  // Not this pair: a chance to say why, then on.
  function askWhy() {
    rejecting = true;
    $('[data-pr-note-label]').textContent = 'Why not? (optional)';
    $('[data-pr-note-save]').textContent = 'Save No';
    $('[data-pr-note-save]').hidden = false;
    $('[data-pr-trip-note]').focus();
  }
  function saveNote(t) {
    var note = $('[data-pr-trip-note]');
    note.blur();
    if (rejecting) {
      tripVote(t, t.entry, 'rejected', note.value, false).then(function () { tripNext(); });
    } else if (t.mine) {
      var exitClip = P.clips[t.exit.clip];
      post(P.trip_url, {exit_job: exitClip.job, exit_run: exitClip.run, exit_key: t.exit.key,
                        entry_key: t.mine.entry_key, note: note.value}).then(function () {
        t.mine.reason = note.value.trim();
      }).catch(function (err) { status.textContent = String(err.message || err); });
    }
  }
  // This page is for reviewing trips: it opens on the first still to do, or
  // with none left, at the top to look them over.
  function startTrips() {
    trip.list = shownTrips().filter(function (t) { return P.clips[t.exit.clip].can_review; });
    if ($('[data-pr-trip]')) $('[data-pr-trip]').hidden = !trip.list.length;
    if (!$('[data-pr-trip]') || !trip.list.length) { trip.on = false; return false; }
    trip.on = true;
    applySpeed(speed);
    tripGo(Math.max(0, trip.list.findIndex(function (t) { return !tripCall(t); })), true);
    return true;
  }

  function paintButton(b, on) {
    b.setAttribute('aria-pressed', on ? 'true' : 'false');
    b.classList.toggle('bg-amber-700', on);
    b.classList.toggle('text-white', on);
    b.classList.toggle('bg-white', !on);
  }
  function paintKinds() {
    $$('[data-pr-kind]').forEach(function (b) {
      var name = b.getAttribute('data-pr-kind');
      paintButton(b, name === kind);
      $('[data-pr-kind-n]', b).textContent = P.trips.filter(function (t) {
        return ofKind(t, name) && ofWho(t);
      }).length;
    });
    paintWho();
  }
  // The Reviewed by menu: who has calls in this type, with how many.
  function paintWho() {
    var menu = $('[data-pr-who]'), counts = {}, trips = P.trips.filter(function (t) { return ofKind(t, kind); });
    if (!menu) return;
    trips.forEach(function (t) { counts[reviewer(t)] = (counts[reviewer(t)] || 0) + 1; });
    var names = Object.keys(counts).filter(Boolean);
    if (who !== '*' && who && names.indexOf(who) < 0) names.push(who);
    names.sort(function (a, b) { return a.toLowerCase() < b.toLowerCase() ? -1 : 1; });
    menu.textContent = '';
    var add = function (value, label, n) {
      var o = document.createElement('option');
      o.value = value;
      o.textContent = label + ' (' + n + ')';
      menu.appendChild(o);
    };
    add('*', 'Anyone', trips.length);
    add('', 'Not reviewed', counts[''] || 0);
    names.forEach(function (name) { add(name, name === 'you' ? 'You' : name, counts[name] || 0); });
    menu.value = who;
  }
  function paintType(t) {
    $$('[data-pr-type]').forEach(function (b) { paintButton(b, b.getAttribute('data-pr-type') === tripType(t)); });
    $('[data-pr-type-why]').textContent = t.type_set ? 'Changed by a reviewer.' :
      t.type_reason ? 'Set automatically: ' + t.type_reason : 'No tube hop seen.';
  }
  // On a trip already called this saves now; otherwise with the Yes or No.
  function setType(t, type) {
    t.type_set = type === t.auto_type ? '' : type;
    paintType(t);
    paintKinds();
    if (!t.mine) return;
    var exitClip = P.clips[t.exit.clip];
    var note = $('[data-pr-trip-note]').value;
    post(P.trip_url, {exit_job: exitClip.job, exit_run: exitClip.run, exit_key: t.exit.key,
                      entry_key: t.mine.entry_key, set_type: true, trip_type: t.type_set, note: note})
      .then(function () { t.mine.reason = note.trim(); })
      .catch(function (err) { status.textContent = String(err.message || err); });
  }

  $$('[data-pr-kind]').forEach(function (b) {
    b.addEventListener('click', function () {
      kind = b.getAttribute('data-pr-kind');
      showList();
    });
  });
  if ($('[data-pr-who]')) $('[data-pr-who]').addEventListener('change', function () {
    who = this.value;
    this.blur();
    showList();
  });
  function showList() {
    paintKinds();
    paintProgress();
    if (mode !== 'trips') return;
    status.textContent = startTrips() ? '' : 'No trips in this list.';
  }

  // ── Wiring ───────────────────────────────────────────────────────────────
  if ($('[data-pr-trip]')) {
    $('[data-pr-trip-yes]').addEventListener('click', function () {
      var t = trip.list[trip.i];
      tripVote(t, t.entry, 'accepted', $('[data-pr-trip-note]').value, false).then(function () { tripNext(); });
    });
    $('[data-pr-trip-no]').addEventListener('click', askWhy);
    $('[data-pr-note-form]').addEventListener('submit', function (ev) {
      ev.preventDefault();
      saveNote(trip.list[trip.i]);
    });
    $$('[data-pr-type]').forEach(function (b) {
      b.addEventListener('click', function () { setType(trip.list[trip.i], b.getAttribute('data-pr-type')); });
    });
    $('[data-pr-trip-next]').addEventListener('click', function () {
      if (trip.i + 1 < trip.list.length) tripGo(trip.i + 1);
    });
    $('[data-pr-trip-back]').addEventListener('click', function () { if (trip.i > 0) tripGo(trip.i - 1); });
    $('[data-pr-trip-first]').addEventListener('click', function () { tripGo(0); });
    $('[data-pr-trip-open]').addEventListener('click', function () {
      var i = nextOpen();
      if (i >= 0) tripGo(i);
      // One tube over the season (memory/91): on to its next day.
      else if (P.tube && P.next_day_url) window.location.href = P.next_day_url;
    });
    $('[data-pr-trip-jump]').addEventListener('submit', function (ev) {
      ev.preventDefault();
      var to = $('[data-pr-trip-to]'), n = parseInt(to.value, 10);
      to.blur();
      if (n >= 1 && n <= trip.list.length) tripGo(n - 1);
      else to.value = trip.i + 1;
    });
    $$('[data-pr-trip-play]').forEach(function (b) {
      b.addEventListener('click', function () { tripPlay(b.getAttribute('data-pr-trip-play')); });
    });
    document.addEventListener('keydown', function (ev) {
      if (!trip.on || /^(INPUT|TEXTAREA|SELECT)$/.test((ev.target || {}).tagName || '')) return;
      // The crop viewer is open: these keys aren't a vote.
      var viewer = document.getElementById('crop-viewer');
      if (viewer && !viewer.classList.contains('hidden')) return;
      var k = ev.key.toLowerCase(), hit = true;
      if (k === 'p') tripPlay('moments');
      else if (k === 'y') $('[data-pr-trip-yes]').click();
      else if (k === 'n') $('[data-pr-trip-no]').click();
      else if (k === 'u') $('[data-pr-trip-open]').click();
      else if (k === ' ') $('[data-pr-toggle]').click();
      else if (k === ',') $('[data-pr-step="-1"]').click();
      else if (k === '.') $('[data-pr-step="1"]').click();
      else if (ev.key === 'ArrowRight') $('[data-pr-trip-next]').click();
      else if (ev.key === 'ArrowLeft') $('[data-pr-trip-back]').click();
      else hit = false;
      if (hit) { ev.preventDefault(); ev.stopPropagation(); }
    }, true);
  }

  // Pauses where it is: a trip's or an event's playback carries on from there.
  var toggle = $('[data-pr-toggle]');
  if (toggle) {
    toggle.addEventListener('click', function () {
      if (!video.paused) { video.pause(); return; }
      var p = video.play();
      if (p && p.catch) p.catch(function () {});
    });
    ['play', 'pause'].forEach(function (name) {
      video.addEventListener(name, function () { toggle.textContent = video.paused ? 'Play' : 'Pause'; });
    });
  }
  $$('[data-pr-step]').forEach(function (b) {
    b.addEventListener('click', function () {
      tp.on = false;
      if (ov) ov.step(Number(b.getAttribute('data-pr-step')));
    });
  });

  // ── Event review (memory/84): the day's events in turn, Yes or No ────────
  var evr = {on: false, i: 0, list: [], action: 'all'};
  var EVENT_CALL = {accepted: 'right', rejected: 'not an event'};
  var ACTION_NAME = {exit: 'Exit', enter: 'Entry', stay: 'Stay'};
  function eventCall(e) {
    if (e.mine) return e.mine;
    return e.accepted ? 'accepted' : e.rejected ? 'rejected' : '';
  }
  function allEvents() {
    var out = [];
    P.clips.forEach(function (c, ci) {
      if (!c.can_review) return;
      c.events.forEach(function (e) { out.push({c: ci, e: e}); });
    });
    out.sort(function (a, b) { return a.e.t - b.e.t; });
    return out;
  }
  function shownEvents() {
    return allEvents().filter(function (x) { return evr.action === 'all' || x.e.action === evr.action; });
  }
  function eventPlay() {
    var x = evr.list[evr.i];
    if (!x) return;
    var c = P.clips[x.c];
    var from = Math.max(0, Math.round((x.e.t - c.offset - PAD) * c.fps));
    tp.on = false;
    $('[data-pr-event-now]').textContent = 'Playing 2 s either side.';
    loadClip(x.c, from, true).then(function () {
      if (ov) ov.focus(x.e.track_id != null && x.e.track_id !== '' ? Number(x.e.track_id) : null);
    });
  }
  function paintClip(ci) {
    var c = P.clips[ci], btn = $('[data-pr-clip-done]');
    if (!c || !btn) return;
    $('[data-pr-clip-name]').textContent = c.title + ' · ' + clock(c.start).slice(11, 16);
    btn.textContent = c.reviewed ? 'Reviewed ✓ (undo)' : 'Mark clip reviewed';
  }
  function eventGo(i, still) {
    evr.i = i;
    var x = evr.list[i], e = x.e, c = P.clips[x.c];
    $('[data-pr-event-title]').textContent = (ACTION_NAME[e.action] || e.action) + ' · tube ' +
      tube(e.reference) + ' · ' + clock(e.clock).slice(11);
    $('[data-pr-event-where]').textContent = 'event ' + (i + 1) + ' of ' + evr.list.length;
    $('[data-pr-event-who]').textContent = 'Clip ' + clock(c.start).slice(11, 16) +
      (e.track_id !== '' && e.track_id != null ? ' · track ' + e.track_id : '') +
      (e.species ? ' · ' + e.species : '') + (e.marker ? ' · marker ' + e.marker : '');
    var call = eventCall(e), callEl = $('[data-pr-event-call]');
    callEl.hidden = !call;
    callEl.textContent = call ? 'Already reviewed: ' + EVENT_CALL[call] +
      (e.called_by ? ' (' + e.called_by + ')' : '') + '. Vote again to change it.' : '';
    $('[data-pr-event-back]').disabled = i === 0;
    $('[data-pr-event-next]').disabled = i + 1 >= evr.list.length;
    $('[data-pr-event-open]').disabled = nextOpenEvent() < 0 && !P.next_open_url;
    paintClip(x.c);
    if (still) {
      var from = Math.max(0, Math.round((e.t - c.offset - PAD) * c.fps));
      $('[data-pr-event-now]').textContent = 'Press P to play it.';
      loadClip(x.c, from, false);
    } else {
      eventPlay();
    }
  }
  function nextOpenEvent() {
    var n = evr.list.length;
    for (var step = 1; step < n; step++) {
      var i = (evr.i + step) % n;
      if (!eventCall(evr.list[i].e)) return i;
    }
    return -1;
  }
  function eventVote(verdict) {
    var x = evr.list[evr.i];
    if (!x) return;
    post(P.clips[x.c].review_url, {event_key: x.e.key, verdict: verdict}).then(function (d) {
      x.e.mine = d.verdict || null;
      x.e.called_by = d.verdict ? 'you' : '';
      x.e.accepted = d.verdict === 'accepted' ? 1 : 0;
      x.e.rejected = d.verdict === 'rejected' ? 1 : 0;
      paintProgress();
      if (evr.i + 1 < evr.list.length) eventGo(evr.i + 1);
      else eventGo(evr.i, true);
      if (P.next_open_url && !evr.list.some(function (y) { return !eventCall(y.e); })) {
        $('[data-pr-event-now]').textContent = 'Every ' + P.tube_label + ' event on this day is reviewed. Next unreviewed (U) goes on to the next day with one left.';
      }
    }).catch(function (err) { status.textContent = String(err.message || err); });
  }
  function startEvents() {
    evr.list = shownEvents();
    var panel = $('[data-pr-event]');
    if (panel) panel.hidden = !evr.list.length;
    if (!panel || !evr.list.length) { evr.on = false; return false; }
    evr.on = true;
    applySpeed(speed);
    eventGo(Math.max(0, evr.list.findIndex(function (x) { return !eventCall(x.e); })), true);
    return true;
  }

  if ($('[data-pr-event]')) {
    $('[data-pr-event-yes]').addEventListener('click', function () { eventVote('accepted'); });
    $('[data-pr-event-no]').addEventListener('click', function () { eventVote('rejected'); });
    $('[data-pr-event-play]').addEventListener('click', eventPlay);
    $('[data-pr-event-next]').addEventListener('click', function () {
      if (evr.i + 1 < evr.list.length) eventGo(evr.i + 1);
    });
    $('[data-pr-event-back]').addEventListener('click', function () { if (evr.i > 0) eventGo(evr.i - 1); });
    $('[data-pr-event-open]').addEventListener('click', function () {
      var i = nextOpenEvent();
      if (i >= 0) eventGo(i);
      // One tube over the season (memory/91): on to the next day with one open.
      else if (P.next_open_url) window.location.href = P.next_open_url;
    });
    $('[data-pr-clip-done]').addEventListener('click', function () {
      var c = P.clips[cur];
      if (!c) return;
      post(c.reviewed_url, {reviewed: !c.reviewed}).then(function (d) {
        c.reviewed = d.reviewed;
        paintClip(cur);
      }).catch(function (err) { status.textContent = String(err.message || err); });
    });
    // A missed exit or entry at the frame the player shows.
    $('[data-pr-add]').addEventListener('submit', function (ev) {
      ev.preventDefault();
      var c = P.clips[cur], out = $('[data-pr-add-out]');
      if (!c) return;
      var body = {frame: Math.round(video.currentTime * c.fps), action: $('[data-pr-add-action]').value,
                  reference: $('[data-pr-add-tube]').value};
      var send = function (force) {
        body.force = !!force;
        return fetch(c.add_url, {method: 'POST', credentials: 'same-origin',
          headers: {'Content-Type': 'application/json', 'X-CSRFToken': csrf()},
          body: JSON.stringify(body)}).then(function (r) { return r.json(); });
      };
      send(false).then(function (d) {
        if (d.duplicate && window.confirm(d.error + ' Add it anyway?')) return send(true);
        return d;
      }).then(function (d) {
        if (!d) return;
        out.textContent = d.ok ? 'Added at ' + clock(c.start).slice(11, 16) + ' clip, frame ' + body.frame + '.'
                               : (d.error || 'Not added.');
      }).catch(function () { out.textContent = 'Not added.'; });
    });
    $$('[data-pr-action]').forEach(function (b) {
      b.addEventListener('click', function () {
        evr.action = b.getAttribute('data-pr-action');
        paintActions();
        paintProgress();
        status.textContent = startEvents() ? '' : 'No events in this list.';
      });
    });
    document.addEventListener('keydown', function (ev) {
      if (!evr.on || /^(INPUT|TEXTAREA|SELECT)$/.test((ev.target || {}).tagName || '')) return;
      var viewer = document.getElementById('crop-viewer');
      if (viewer && !viewer.classList.contains('hidden')) return;
      var k = ev.key.toLowerCase(), hit = true;
      if (k === 'p') eventPlay();
      else if (k === 'y') $('[data-pr-event-yes]').click();
      else if (k === 'n') $('[data-pr-event-no]').click();
      else if (k === 'u') $('[data-pr-event-open]').click();
      else if (k === ' ') $('[data-pr-toggle]').click();
      else if (k === ',') $('[data-pr-step="-1"]').click();
      else if (k === '.') $('[data-pr-step="1"]').click();
      else if (ev.key === 'ArrowRight') $('[data-pr-event-next]').click();
      else if (ev.key === 'ArrowLeft') $('[data-pr-event-back]').click();
      else hit = false;
      if (hit) { ev.preventDefault(); ev.stopPropagation(); }
    }, true);
  }
  function paintActions() {
    $$('[data-pr-action]').forEach(function (b) { paintButton(b, b.getAttribute('data-pr-action') === evr.action); });
  }

  // ── Interaction review (memory/88) ───────────────────────────────────────
  // Each of the day's interactions in turn: Yes / No (with a reason), and for
  // a real one whether its start and end were right — Right, Set here (the
  // frame on screen), or drag that end on the strip. Review data only.
  var IREASONS = ['not an interaction', 'wrong tube or insect', 'wrong track', "can't tell"];
  var ir = {on: false, i: 0, list: [], drag: null, win: null};
  function allInteractions() {
    var out = [];
    P.clips.forEach(function (c, ci) {
      if (!c.can_review) return;
      (c.interactions || []).forEach(function (x) { out.push({c: ci, x: x}); });
    });
    out.sort(function (a, b) { return a.x.t - b.x.t; });
    return out;
  }
  // Time into the clip, as on the clip page (the clip's own clock is in the title).
  function iClock(c, frame) {
    var sec = frame / c.fps, m = Math.floor(sec / 60);
    return String(m).padStart(2, '0') + ':' + (sec - m * 60).toFixed(2).padStart(5, '0');
  }
  function iTrue(x) {
    var k = x.call || {};
    return [k.true_start != null ? k.true_start : x.start, k.true_end != null ? k.true_end : x.end];
  }
  function iOff(c, frames) {
    var s = frames / c.fps;
    return (s >= 0 ? '+' : '−') + Math.abs(s).toFixed(2) + ' s';
  }
  function iWith(x) { return x.relation === 'in_reference' ? 'in tube ' + tube(x.with) : 'near track ' + x.with; }
  function iFrameNow(ci) {
    var c = P.clips[ci];
    return cur === ci && ov ? ov.frame() : Math.round(video.currentTime * c.fps);
  }
  function iButton(label, on, color, fn) {
    var b = document.createElement('button');
    b.type = 'button';
    b.textContent = label;
    b.setAttribute('aria-pressed', on ? 'true' : 'false');
    var C = {red: ['bg-red-700 border-red-700 text-white', 'bg-white border-red-300 text-red-800'],
             gray: ['bg-gray-700 border-gray-700 text-white', 'bg-white border-gray-300 text-gray-800'],
             blue: ['bg-blue-700 border-blue-700 text-white', 'bg-white border-blue-300 text-blue-800']}[color];
    b.className = 'h-10 px-3 rounded border font-semibold ' + (on ? C[0] : C[1]);
    b.addEventListener('click', fn);
    return b;
  }
  function iVote(verdict, extra, advance) {
    var it = ir.list[ir.i];
    if (!it) return Promise.resolve();
    extra = extra || {};
    return post(P.clips[it.c].ireview_url, {interaction_key: it.x.key, verdict: verdict,
      reason: extra.reason || '', true_start_frame: extra.true_start, true_end_frame: extra.true_end})
      .then(function (d) {
        it.x.call = d.call;
        paintProgress();
        if (advance && ir.i + 1 < ir.list.length) interGo(ir.i + 1);
        else interGo(ir.i, true, true);
      }).catch(function (err) { status.textContent = String(err.message || err); interPaint(); });
  }
  function setEnd(which, frame) {
    var it = ir.list[ir.i];
    if (!it) return;
    var t = iTrue(it.x);
    if (which === 'start') t[0] = frame; else t[1] = frame;
    if (t[0] > t[1]) { status.textContent = 'The start must come before the end.'; return; }
    iVote('accepted', {true_start: t[0], true_end: t[1]});
  }
  function interPlay() {
    var it = ir.list[ir.i];
    if (!it) return;
    var c = P.clips[it.x ? it.c : 0], t = iTrue(it.x);
    var from = Math.max(0, Math.min(it.x.start, t[0]) - Math.round(c.fps));
    var to = Math.max(it.x.end, t[1]) + Math.round(c.fps);
    tp.on = false;
    ir.stopAt = {c: it.c, frame: to};
    $('[data-pr-inter-now]').textContent = 'Playing it, 1 s either side.';
    loadClip(it.c, from, true).then(function () {
      if (ov) ov.focus(it.x.track_id != null && it.x.track_id !== '' ? Number(it.x.track_id) : null);
    });
  }
  function interPaint(live) {
    var it = ir.list[ir.i];
    if (!it) return;
    var x = it.x, c = P.clips[it.c], k = x.call || {}, t = live || iTrue(x);
    var callEl = $('[data-pr-inter-call]');
    callEl.hidden = !k.verdict;
    callEl.textContent = k.verdict ? 'Already reviewed: ' + (k.verdict === 'accepted' ? 'real' : 'not right') +
      (k.reason ? ' (' + k.reason + ')' : '') + (k.by ? ' · ' + k.by : '') + '. Vote again to change it.' : '';
    $('[data-pr-inter-yes]').setAttribute('aria-pressed', k.verdict === 'accepted' ? 'true' : 'false');
    $('[data-pr-inter-no]').setAttribute('aria-pressed', k.verdict === 'rejected' ? 'true' : 'false');
    var reasons = $('[data-pr-inter-reasons]');
    reasons.hidden = k.verdict !== 'rejected';
    reasons.innerHTML = '';
    IREASONS.forEach(function (why) {
      reasons.appendChild(iButton(why, k.reason === why, 'red', function () {
        iVote('rejected', {reason: k.reason === why ? '' : why});
      }));
    });
    $('[data-pr-inter-ends]').hidden = k.verdict !== 'accepted';
    ['start', 'end'].forEach(function (which) {
      var row = $('[data-pr-inter-end="' + which + '"]'), i = which === 'start' ? 0 : 1;
      var detected = i ? x.end : x.start, fixed = k['true_' + which];
      row.innerHTML = '';
      var name = document.createElement('span');
      name.className = 'w-10 font-semibold text-gray-900';
      name.textContent = i ? 'End' : 'Start';
      var at = document.createElement('button');
      at.type = 'button';
      at.className = 'font-mono text-amber-800 underline min-h-[40px]';
      at.textContent = iClock(c, fixed != null ? fixed : detected);
      at.title = 'Jump to the ' + which;
      at.addEventListener('click', function () { loadClip(it.c, fixed != null ? fixed : detected, false); });
      row.appendChild(name); row.appendChild(at);
      row.appendChild(iButton('Right', fixed == null, 'gray', function () {
        var tt = iTrue(x), o = {true_start: tt[0], true_end: tt[1]};
        o['true_' + which] = null;
        iVote('accepted', o);
      }));
      row.appendChild(iButton('Set here', fixed != null, 'blue', function () { setEnd(which, iFrameNow(it.c)); }));
      if (fixed != null) {
        var off = document.createElement('span');
        off.className = 'text-blue-800';
        off.textContent = 'was ' + iClock(c, detected) + ' (' + iOff(c, fixed - detected) + ')';
        row.appendChild(off);
      }
    });
    // The strip spans the whole clip, so the interaction's bar is in proportion to it.
    if (!ir.win || !ir.drag) {
      var hi = Math.max(x.end, t[1]) + 1;
      if (c.duration) hi = Math.max(hi, Math.floor(c.duration * c.fps));
      ir.win = [0, hi];
    }
    var pct = function (f) { return (100 * (f - ir.win[0]) / (ir.win[1] - ir.win[0])) + '%'; };
    var det = $('[data-pr-istrip-detected]'), tru = $('[data-pr-istrip-true]');
    det.style.left = pct(x.start); det.style.width = 'calc(' + pct(x.end + 1) + ' - ' + pct(x.start) + ')';
    tru.style.left = pct(t[0]); tru.style.width = 'calc(' + pct(t[1] + 1) + ' - ' + pct(t[0]) + ')';
    tru.style.display = k.verdict === 'rejected' ? 'none' : '';
    $('[data-pr-ihandle="start"]').style.left = pct(t[0]);
    $('[data-pr-ihandle="end"]').style.left = pct(t[1] + 1);
    $('[data-pr-istrip-from]').textContent = iClock(c, ir.win[0]);
    $('[data-pr-istrip-to]').textContent = iClock(c, ir.win[1]);
    var notes = [];
    if (t[0] !== x.start) notes.push('start ' + iClock(c, t[0]) + ' (' + iOff(c, t[0] - x.start) + ')');
    if (t[1] !== x.end) notes.push('end ' + iClock(c, t[1]) + ' (' + iOff(c, t[1] - x.end) + ')');
    $('[data-pr-istrip-note]').textContent = notes.length ? 'True ' + notes.join(', ') + (live ? ' — let go to save' : '') : '';
    interHead();
  }
  function interHead() {
    var it = ir.list[ir.i], n = $('[data-pr-istrip-now]');
    if (!n || !it || !ir.win) return;
    var f = cur === it.c && ov ? ov.frame() : -1;
    n.hidden = f < ir.win[0] || f > ir.win[1];
    if (!n.hidden) n.style.left = (100 * (f - ir.win[0]) / (ir.win[1] - ir.win[0])) + '%';
  }
  // ``still``: show it without playing; ``keep``: the same one again after a save.
  function interGo(i, still, keep) {
    if (!keep || ir.i !== i) ir.win = null;
    ir.i = i;
    var it = ir.list[i], x = it.x, c = P.clips[it.c];
    $('[data-pr-inter-title]').textContent = 'Track ' + x.track_id + ' ' + iWith(x) + ' · ' + clock(x.clock).slice(11);
    $('[data-pr-inter-where]').textContent = 'interaction ' + (i + 1) + ' of ' + ir.list.length;
    $('[data-pr-inter-who]').textContent = 'Clip ' + clock(c.start).slice(11, 16) + ' · ' +
      ((x.end - x.start + 1) / c.fps).toFixed(2) + ' s detected';
    $('[data-pr-inter-back]').disabled = i === 0;
    $('[data-pr-inter-next]').disabled = i + 1 >= ir.list.length;
    $('[data-pr-inter-open]').disabled = nextOpenInter() < 0;
    interPaint();
    if (keep) return;
    if (still) {
      $('[data-pr-inter-now]').textContent = 'Press P to play it.';
      loadClip(it.c, Math.max(0, x.start - Math.round(c.fps)), false);
    } else interPlay();
  }
  function nextOpenInter() {
    var n = ir.list.length;
    for (var step = 1; step < n; step++) {
      var i = (ir.i + step) % n;
      if (!ir.list[i].x.call) return i;
    }
    return -1;
  }
  function startInteractions() {
    ir.list = allInteractions();
    var panel = $('[data-pr-inter]');
    if (panel) panel.hidden = !ir.list.length;
    if (!panel || !ir.list.length) { ir.on = false; return false; }
    ir.on = true;
    applySpeed(speed);
    interGo(Math.max(0, ir.list.findIndex(function (it) { return !it.x.call; })), true);
    return true;
  }
  if (ov) ov.onFrame(function (info) {
    if (!ir.on) return;
    interHead();
    if (ir.stopAt && ir.stopAt.c === cur && info.frame >= ir.stopAt.frame) {
      ir.stopAt = null; video.pause();
      $('[data-pr-inter-now]').textContent = 'Played. Vote, or play it again.';
    }
  });
  if ($('[data-pr-inter]')) {
    $('[data-pr-inter-yes]').addEventListener('click', function () {
      var it = ir.list[ir.i];
      if (!it) return;
      // Yes on one already called real keeps its ends; a new Yes moves on.
      if (it.x.call && it.x.call.verdict === 'accepted') return;
      iVote('accepted', {}, true);
    });
    $('[data-pr-inter-no]').addEventListener('click', function () {
      var it = ir.list[ir.i];
      if (it && !(it.x.call && it.x.call.verdict === 'rejected')) iVote('rejected');
    });
    $('[data-pr-inter-play]').addEventListener('click', interPlay);
    $('[data-pr-inter-next]').addEventListener('click', function () { if (ir.i + 1 < ir.list.length) interGo(ir.i + 1); });
    $('[data-pr-inter-back]').addEventListener('click', function () { if (ir.i > 0) interGo(ir.i - 1); });
    $('[data-pr-inter-open]').addEventListener('click', function () {
      var i = nextOpenInter();
      if (i >= 0) interGo(i);
    });
    var stripEl = $('[data-pr-istrip]');
    var frameAt = function (clientX) {
      var b = stripEl.getBoundingClientRect();
      var f = Math.min(1, Math.max(0, (clientX - b.left) / b.width));
      return Math.round(ir.win[0] + f * (ir.win[1] - ir.win[0]));
    };
    stripEl.addEventListener('click', function (ev) {
      var it = ir.list[ir.i];
      if (!it || !ir.win || ev.target.hasAttribute('data-pr-ihandle')) return;
      ir.stopAt = null;
      loadClip(it.c, frameAt(ev.clientX), false);
    });
    $$('[data-pr-ihandle]').forEach(function (h) {
      var which = h.getAttribute('data-pr-ihandle');
      h.addEventListener('pointerdown', function (ev) {
        var it = ir.list[ir.i];
        if (!it || cur !== it.c) return;
        ev.preventDefault();
        if (h.setPointerCapture) h.setPointerCapture(ev.pointerId);
        video.pause(); ir.stopAt = null;
        ir.drag = {t: iTrue(it.x).slice()};
      });
      h.addEventListener('pointermove', function (ev) {
        if (!ir.drag) return;
        var f = frameAt(ev.clientX), t = ir.drag.t;
        if (which === 'start') t[0] = Math.min(f, t[1]); else t[1] = Math.max(f - 1, t[0]);
        if (ov) ov.seekFrame(which === 'start' ? t[0] : t[1]);
        interPaint(t);
      });
      var drop = function () {
        if (!ir.drag) return;
        var t = ir.drag.t, it = ir.list[ir.i], was = iTrue(it.x);
        ir.drag = null;
        if (t[0] !== was[0] || t[1] !== was[1] || !(it.x.call && it.x.call.verdict === 'accepted')) {
          iVote('accepted', {true_start: t[0], true_end: t[1]});
        } else interPaint();
      };
      h.addEventListener('pointerup', drop);
      h.addEventListener('pointercancel', drop);
      h.addEventListener('keydown', function (ev) {
        if (ev.key !== 'ArrowLeft' && ev.key !== 'ArrowRight') return;
        var it = ir.list[ir.i];
        if (!it) return;
        ev.preventDefault(); ev.stopPropagation();
        var t = iTrue(it.x).slice(), step = ev.key === 'ArrowLeft' ? -1 : 1;
        if (which === 'start') t[0] = Math.min(t[0] + step, t[1]); else t[1] = Math.max(t[1] + step, t[0]);
        loadClip(it.c, which === 'start' ? t[0] : t[1], false);
        iVote('accepted', {true_start: t[0], true_end: t[1]});
      });
    });
    document.addEventListener('keydown', function (ev) {
      if (!ir.on || /^(INPUT|TEXTAREA|SELECT)$/.test((ev.target || {}).tagName || '')) return;
      if (ev.target && ev.target.hasAttribute && ev.target.hasAttribute('data-pr-ihandle') &&
          (ev.key === 'ArrowLeft' || ev.key === 'ArrowRight')) return;
      var viewer = document.getElementById('crop-viewer');
      if (viewer && !viewer.classList.contains('hidden')) return;
      var k = ev.key.toLowerCase(), hit = true, it = ir.list[ir.i];
      if (k === 'p') interPlay();
      else if (k === 'y') $('[data-pr-inter-yes]').click();
      else if (k === 'n') $('[data-pr-inter-no]').click();
      else if (k === 'u') $('[data-pr-inter-open]').click();
      else if ((k === '[' || k === ']') && it) setEnd(k === '[' ? 'start' : 'end', iFrameNow(it.c));
      else if (k === ' ') $('[data-pr-toggle]').click();
      else if (k === ',') $('[data-pr-step="-1"]').click();
      else if (k === '.') $('[data-pr-step="1"]').click();
      else if (ev.key === 'ArrowRight') $('[data-pr-inter-next]').click();
      else if (ev.key === 'ArrowLeft') $('[data-pr-inter-back]').click();
      else hit = false;
      if (hit) { ev.preventDefault(); ev.stopPropagation(); }
    }, true);
  }

  // ── Events, trips or interactions ────────────────────────────────────────
  var mode = 'events';
  try {
    var saved = localStorage.getItem('pr-mode');
    mode = saved === 'trips' || saved === 'interactions' ? saved : 'events';
  } catch (e) {}
  // Interactions name no tube: a tube's review has none (memory/91).
  if (P.tube && mode === 'interactions') mode = 'events';
  function paintModes() {
    var counts = {events: allEvents().length, trips: P.trips.length, interactions: allInteractions().length};
    $$('[data-pr-mode]').forEach(function (b) {
      var name = b.getAttribute('data-pr-mode');
      paintButton(b, name === mode);
      $('[data-pr-mode-n]', b).textContent = counts[name];
      if (P.tube && name === 'interactions') {
        b.disabled = true;
        b.title = "Interactions aren't tied to a tube. Pick All tubes to review them.";
        b.classList.add('text-gray-400');
        $('[data-pr-mode-n]', b).textContent = '—';
      }
    });
    $$('[data-pr-trips-only]').forEach(function (el) { el.hidden = mode !== 'trips'; });
    $$('[data-pr-events-only]').forEach(function (el) { el.hidden = mode !== 'events'; });
  }
  function setMode(name) {
    if (P.tube && name === 'interactions') return;
    mode = name;
    try { localStorage.setItem('pr-mode', name); } catch (e) {}
    paintModes();
    paintProgress();
    if (mode !== 'interactions') {
      ir.on = false;
      if ($('[data-pr-inter]')) $('[data-pr-inter]').hidden = true;
    }
    if (mode === 'interactions') {
      trip.on = false; evr.on = false;
      if ($('[data-pr-trip]')) $('[data-pr-trip]').hidden = true;
      if ($('[data-pr-event]')) $('[data-pr-event]').hidden = true;
      status.textContent = startInteractions() ? '' : 'No interactions to review on this day.';
    } else if (mode === 'events') {
      trip.on = false;
      if ($('[data-pr-trip]')) $('[data-pr-trip]').hidden = true;
      if (!startEvents()) status.textContent = 'No events to review on this day.';
      else status.textContent = '';
    } else {
      evr.on = false;
      if ($('[data-pr-event]')) $('[data-pr-event]').hidden = true;
      paintKinds();
      if (!startTrips()) status.textContent = 'No suggested trips on this day.';
      else status.textContent = '';
    }
  }
  $$('[data-pr-mode]').forEach(function (b) {
    b.addEventListener('click', function () { setMode(b.getAttribute('data-pr-mode')); });
  });

  ['[data-pr-place]', '[data-pr-day]', '[data-pr-tube]'].forEach(function (sel) {
    if ($(sel)) $(sel).addEventListener('change', function () { window.location.href = this.value; });
  });
  paintActions();
  if (!P.clips.length) {
    paintModes();
    status.textContent = 'No analysed clips with an Events or Interactions step on this day.';
  } else {
    // A pipeline with interactions and no events opens on its interactions.
    if (mode === 'events' && !allEvents().length && allInteractions().length) mode = 'interactions';
    setMode(mode);
    if (!evr.on && !trip.on && !ir.on) loadClip(0, 0, false);
  }
})();
