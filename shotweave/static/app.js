"use strict";
const $ = id => document.getElementById(id);
const player = $("player");
let objectMode = false, evidence = null, reference = null;
const objectUrl = h => "/api/objects/" + h.video + "/" + h.track;
const events = {visible:"Full track", center:"In center", right:"Cross right", left:"Cross left", still:"Still in frame", stable:"Low motion · 1 s", wide:"Low motion · wider", strict:"Low motion · strict", visit:"Center visit"};
const motionHints = {
  stable: "One-second windows after camera compensation. Review the clip to confirm a stop.",
  wide: "Uses up to one extra second on either side. Short changes in direction can be missed.",
  strict: "Checks both local motion and surrounding frames. Fewer false alarms can mean more missed stops."
};
const base = id => "/api/videos/" + id;
const headers = {"X-ShotWeave": "1"};
let library = [], active, cursor, stopAt, revision = 0, selection = 0;
const clock = time => String(Math.floor(time / 60)).padStart(2, "0") + ":" +
  (Math.floor(time * 10 + 0.001) % 600 / 10).toFixed(1).padStart(4, "0");
const range = h => clock(h.start) + " – " + clock(h.end);
function node(tag, text, cls) {
  const e = document.createElement(tag);
  if (text !== null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}
function message(text) { $("message").textContent = text; }
async function api(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === "string" ? error.detail : "Check your input and try again.");
  }
  return response.json();
}
window.addEventListener("unhandledrejection", e => message(e.reason.message));
function seek(hit) {
  player.pause();
  stopAt = null;
  active = hit;
  player.currentTime = hit.start;
  $("range").textContent = range(hit);
  for (const b of $("events").children) b.classList.toggle("active", +b.dataset.ordinal === hit.ordinal);
  const band = $("band");
  if (band) {
    band.hidden = !hit.track;
    const duration = library.find(v => v.id === hit.video).seconds;
    band.style.left = 100*hit.start/duration + "%";
    band.style.width = 100*(hit.end-hit.start)/duration + "%";
  }
  draw();
  $("export").hidden = hit.track && hit.end - hit.start > 30;
  $("export").href = hit.track ? objectUrl(hit) + "/clip/" + hit.ordinal : base(hit.video) + "/clip/" + hit.position + "?pair=" + (hit.transition != null);
  for (const b of $("track").querySelectorAll("button")) {
    b.classList.toggle("active", !hit.track && +b.dataset.end > hit.start && +b.dataset.time < hit.end);
  }
}
async function select(hit, button) {
  const token = ++selection;
  for (const b of $("results").children) b.classList.toggle("active", b === button);
  const v = library.find(x => x.id === hit.video);
  const source = base(v.id) + "/media";
  if (player.getAttribute("src") !== source) player.src = source;
  player.pause();
  $("name").textContent = v.name;
  $("stats").textContent = v.shots + (v.shots === 1 ? " shot · " : " shots · ") + v.encoded + " frames encoded";
  $("duration").textContent = clock(v.seconds);
  const [shots, info] = await Promise.all([api(base(v.id) + "/timeline"),hit.track ? api(objectUrl(hit)) : null]);
  if (token !== selection) return;
  evidence = info;
  $("evidence").hidden = !info;
  $("events").replaceChildren();
  $("events").scrollTop = 0;
  if (info) {
    $("identity").textContent = info.label + " #" + hit.track + " · " + info.path.length + " observations" + (info.joins.length ? " · " + info.joins.length + " rejoined" : "");
    $("similar").title = info.reid ? "Rank same-class tracks by Re-ID, CLIP and color" : "Compare CLIP crops";
    for (const interval of info.events) {
      const b = node("button", events[interval.kind] + " · " + (interval.end-interval.start).toFixed(1) + "s");
      b.title = range(interval);
      b.onclick = () => {seek({...hit,...interval}); draw();};
      b.dataset.ordinal = interval.ordinal;
      $("events").append(b);
    }
  }
  const strip = $("track");
  strip.replaceChildren();
  strip.style.gap = shots.length > 100 ? "0" : "2px";
  for (const s of shots) {
    const b = node("button");
    b.style.flex = String(s.end - s.start);
    b.style.setProperty("--level", Math.min(100, 10 + 800 * s.motion) + "%");
    b.dataset.time = s.start;
    b.dataset.end = s.end;
    b.title = range(s) + " · change " + (s.motion * 100).toFixed(1) + "%";
    b.setAttribute("aria-label", b.title);
    b.onclick = () => {
      evidence = null;
      $("evidence").hidden = true;
      for (const item of $("results").children) item.classList.remove("active");
      seek({...s, video:v.id});
    };
    strip.append(b);
  }
  const band = node("span");
  band.id = "band";
  strip.append(band);
  cursor = node("b");
  strip.append(cursor);
  seek(hit);
}
function card(hit) {
  const b = node("button", null, "item");
  const thumb = node("div", null, hit.track ? "thumb crop" : "thumb");
  for (let i = 0; i < (hit.transition == null ? 1 : 2); i++) {
    const img = node("img");
    img.src = hit.track ? objectUrl(hit) + "/thumb" : base(hit.video) + "/thumb/" + (hit.position + i);
    img.alt = "";
    thumb.append(img);
  }
  const meta = node("div", null, "meta");
  if (hit.track) meta.append(node("span", hit.label + " #" + hit.track + " · " + events[hit.kind], "object-label"));
  meta.append(node("span", hit.name), node("span", range(hit), "time"));
  const score = hit.track && hit.score == null && $("label").value ? "Detector " + hit.confidence.toFixed(3) : hit.track && hit.score == null ? (hit.end-hit.start).toFixed(2) + " s" : hit.score == null ? "Change " + (hit.motion * 100).toFixed(1) + "%" :
    (hit.ranker === "reid" ? "Re-ID mix " : hit.transition == null ? "Cosine " : "Pair ") + hit.score.toFixed(3);
  meta.append(node("span", score, "score"));
  if (hit.evidence?.length) b.title = hit.evidence.map(x => x.toFixed(3)).join(" → ");
  b.append(thumb, meta);
  b.onclick = () => select(hit, b);
  return b;
}
async function search() {
  const token = ++revision;
  ++selection;
  const params = new URLSearchParams();
  if (objectMode && reference) {
    params.set("example_video",reference.video);
    params.set("example_track",reference.track);
  }
  const fields = objectMode ? ["q","video","start","end","label","kind","min_confidence","seconds"] : ["q","then","video","start","end","motion"];
  for (const key of fields) {
    if ($(key).value.trim()) params.set(key, $(key).value.trim());
  }
  const hits = await api((objectMode ? "/api/objects?" : "/api/search?") + params);
  if (token !== revision) return;
  $("title").textContent = objectMode ? (reference ? "Similar objects" : "Track matches") : params.has("then") ? "Ordered matches" : params.has("q") ? "Matches" : "Shot browser";
  $("count").textContent = hits.length + (hits.length === 24 ? " shown" : hits.length === 1 ? " result" : " results");
  $("results").replaceChildren(...hits.map(card));
  $("results").scrollTop = 0;
  $("workspace").hidden = !hits.length;
  if (hits.length) {
    message(objectMode ? motionHints[$("kind").value] || "" : "");
    await select(hits[0], $("results").firstElementChild);
  } else {
    message(objectMode && !library.some(v => v.tracks) ? "No tracks indexed. Install YOLOX and re-index the sample or add a video." : "No matching intervals. Try wider filters.");
    ++selection;
    player.pause();
  }
}
function mode(on) {
  objectMode = on;
  $("shots").setAttribute("aria-pressed",String(!on));
  $("objects").setAttribute("aria-pressed",String(on));
  $("order").hidden = $("motion").hidden = on;
  for (const id of ["label","kind","min_confidence","minimum"]) $(id).hidden = !on;
  $("then").value = "";
  $("then").hidden = true;
  $("order").textContent = "＋ Then";
  $("order").setAttribute("aria-pressed","false");
  clearReference();
  return search();
}
function clearReference() {
  reference = null;
  $("q").placeholder = objectMode ? "Describe an object, e.g. a white car" : "Describe a scene in English";
}
$("shots").onclick = () => mode(false);
$("objects").onclick = () => mode(true);
$("similar").onclick = () => {
  reference = active;
  $("min_confidence").value = "";
  $("video").value = $("label").value = $("q").value = $("seconds").value = $("start").value = $("end").value = "";
  $("kind").value = "visible";
  if (evidence?.reid) $("label").value = active.label;
  $("q").placeholder = "Similar to " + active.label + " #" + active.track + " in " + active.name;
  search();
};
$("q").oninput = clearReference;
$("min_confidence").onchange = $("label").onchange = $("kind").onchange = search;
function reset() {
  clearReference();
  $("search").reset();
  $("then").hidden = true;
  $("order").textContent = "＋ Then";
  $("order").setAttribute("aria-pressed", "false");
  return search();
}
async function refresh(key) {
  const all = await api("/api/videos");
  const pending = all.find(v => v.state === "indexing");
  const job = all.find(v => v.id === key);
  if (pending) {
    $("upload").disabled = $("first").disabled = true;
    message("Indexing " + pending.name + " · " + clock(pending.seconds) + " processed");
    setTimeout(() => refresh(pending.id), 700);
    return;
  }
  $("upload").disabled = $("first").disabled = false;
  library = all.filter(v => v.state === "ready");
  $("workspace").hidden = !library.length;
  $("empty").hidden = !!library.length;
  $("summary").textContent = library.length + (library.length === 1 ? " video" : " videos") +
    " · " + library.reduce((n,v) => n + v.shots, 0) + " shots";
  const categories = await api("/api/categories");
  $("objects").disabled = !categories.enabled && !categories.labels.length;
  $("objects").title = categories.enabled ? "Browse tracked objects" : "Install YOLOX to index objects";
  $("label").replaceChildren(new Option("Any class",""),...categories.labels.map(l=>new Option(l.replaceAll("_"," "),l)));
  $("summary").textContent += " · " + library.reduce((n,v)=>n+(v.tracks||0),0) + " tracks";
  $("video").replaceChildren(new Option("All videos", ""), ...library.map(v => new Option(v.name, v.id)));
  if (library.length) {
    await reset();
    if (job?.state === "ready") {
      $("video").value = key;
      await search();
    }
  } else {
    active = null;
    player.removeAttribute("src");
    player.load();
    message("");
  }
  if (job?.error) message(job.error);
}
$("order").onclick = () => {
  const field = $("then");
  field.hidden = !field.hidden;
  $("order").textContent = field.hidden ? "＋ Then" : "Then ×";
  $("order").setAttribute("aria-pressed", String(!field.hidden));
  if (field.hidden) { field.value = ""; search(); }
  else field.focus();
};
$("search").onsubmit = e => { e.preventDefault(); search(); };
$("motion").onchange = $("video").onchange = search;
$("clearFilters").onclick = reset;
$("upload").onclick = $("first").onclick = () => $("file").click();
$("file").onchange = async e => {
  const file = e.target.files[0];
  if (!file) return;
  e.target.value = "";
  if (file.size > 512 * 1024 ** 2) return message("Maximum file size is 512 MiB.");
  message("Adding " + file.name + "…");
  const job = await api("/api/videos?name=" + encodeURIComponent(file.name), {
    method:"POST", headers:{...headers,"Content-Type":"video/mp4"}, body:file
  });
  await refresh(job.id);
};
$("remove").onclick = async () => {
  if (active && confirm("Remove this local copy and its search index?")) {
    await api(base(active.video), {method:"DELETE",headers});
    await refresh();
  }
};
$("play").onclick = () => {
  if (!active) return;
  player.currentTime = active.start;
  stopAt = active.end;
  player.play();
};
function draw() {
  const canvas = $("overlay"), ctx = canvas.getContext("2d");
  if (canvas.width !== player.clientWidth || canvas.height !== player.clientHeight) {
    canvas.width = player.clientWidth;
    canvas.height = player.clientHeight;
  }
  ctx.clearRect(0,0,canvas.width,canvas.height);
  if (!evidence || !active?.track || !player.videoWidth) return;
  const scale = Math.min(canvas.width/player.videoWidth,canvas.height/player.videoHeight);
  const w = player.videoWidth*scale, h = player.videoHeight*scale;
  ctx.save();
  ctx.translate((canvas.width-w)/2,(canvas.height-h)/2);
  if (["center","visit"].includes(active.kind)) {
    ctx.fillStyle = "#70e8b622";
    ctx.fillRect(w/3,0,w/3,h);
  }
  if (["right","left"].includes(active.kind)) {
    ctx.fillStyle = "#ffffff99";
    ctx.fillRect(w/2,0,1,h);
  }
  const now=player.currentTime, path=evidence.path;
  let low=0, high=path.length;
  while (low<high) {
    const mid=(low+high)>>1;
    if (path[mid][0]<=now+.00001) low=mid+1;
    else high=mid;
  }
  const a=path[low-1], b=path[low];
  if (!a || now-a[0]>.24) {ctx.restore(); return;}
  const f=b && b[0]-a[0]<.35 ? Math.max(0,(now-a[0])/(b[0]-a[0])) : 0;
  const [,x,y,r,d] = a.map((v,i)=>f ? v+(b[i]-v)*f : v);
  ctx.lineWidth=2;
  ctx.strokeStyle="#76ffc2";
  ctx.shadowColor="#000";
  ctx.shadowBlur=3;
  ctx.beginPath();
  for(let j=Math.max(0,low-15);j<low;j++){
    const p=path[j];
    const move=j===0 || p[0]-path[j-1][0]>.35;
    ctx[move?"moveTo":"lineTo"]((p[1]+p[3])*w/2,(p[2]+p[4])*h/2);
  }
  ctx.lineTo((x+r)*w/2,(y+d)*h/2);
  ctx.stroke();
  ctx.strokeRect(x*w,y*h,(r-x)*w,(d-y)*h);
  const tag=evidence.label+" #"+active.track;
  ctx.font="bold 13px sans-serif";
  ctx.shadowBlur=0;
  const tw=ctx.measureText(tag).width+12, tx=Math.min(x*w,w-tw),ty=Math.max(0,y*h-22);
  ctx.fillStyle="#76ffc2";
  ctx.fillRect(tx,ty,tw,22);
  ctx.fillStyle="#10151d";
  ctx.fillText(tag,tx+6,ty+16);
  ctx.restore();
}
player.onseeked = draw;
new ResizeObserver(draw).observe(player);
function tick() {
  draw();
  if (cursor && player.duration) cursor.style.left = 100 * player.currentTime / player.duration + "%";
  if (stopAt != null && player.currentTime >= stopAt) {
    player.pause();
    stopAt = null;
  }
  if (!player.paused) requestAnimationFrame(tick);
}
player.onplay = tick;
player.ontimeupdate = () => { if (player.paused) tick(); };
refresh();
