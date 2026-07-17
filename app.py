"""
app.py — AI Orchestra web interface (pro)
Local server with: chat history, projects, project-folder access,
model discovery, settings, orbital home screen.

Run:  python app.py   →  opens http://127.0.0.1:5000
"""

from __future__ import annotations

import os
import json
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from flask import (Flask, request, jsonify, Response, session,
                   redirect, url_for)
from ai_orchestra import build_orchestra, Mode

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", uuid.uuid4().hex)
ACCESS_PASSWORD = os.getenv("ACCESS_PASSWORD", "")
orch = build_orchestra(project="mycs.app")

LOGIN_HTML = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Orchestra — Sign in</title><style>
body{margin:0;height:100vh;display:flex;align-items:center;justify-content:center;
background:#0d1117;color:#e8eef7;font-family:"Segoe UI",Arial,sans-serif}
.box{background:#161b26;border:1px solid #263041;border-radius:16px;
padding:34px 30px;width:min(340px,90vw);text-align:center}
.logo{width:44px;height:44px;border-radius:50%;margin:0 auto 14px;
background:radial-gradient(circle at 40% 35%,#eaf7ff,#48b8ff 45%,#12457a);
border:2px solid #c9a24b}
h1{font-size:17px;margin:0 0 4px}p{color:#8a99b0;font-size:12px;margin:0 0 18px}
input{width:100%;background:#1c2230;color:#e8eef7;border:1px solid #263041;
border-radius:10px;padding:12px;font-size:15px;margin-bottom:12px;box-sizing:border-box}
button{width:100%;background:#c9a24b;color:#1a1300;border:none;border-radius:10px;
padding:12px;font-size:15px;font-weight:600;cursor:pointer}
.err{color:#f07b7b;font-size:12px;margin-top:10px}</style></head><body>
<form class="box" method="post">
<div class="logo"></div><h1>AI Orchestra</h1><p>farashah.dev · private access</p>
<input type="password" name="password" placeholder="Password" autofocus>
<button>Sign in</button>{ERR}</form></body></html>"""


@app.before_request
def guard():
    if not ACCESS_PASSWORD:
        return None  # بدون رمز: فقط برای اجرای محلی
    if request.path in ("/login", "/manifest.json") or session.get("auth"):
        return None
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    err = ""
    if request.method == "POST":
        if request.form.get("password", "") == ACCESS_PASSWORD:
            session["auth"] = True
            session.permanent = True
            return redirect("/")
        err = '<div class="err">Wrong password</div>'
    return Response(LOGIN_HTML.replace("{ERR}", err),
                    mimetype="text/html; charset=utf-8")


@app.route("/manifest.json")
def manifest():
    return jsonify({
        "name": "AI Orchestra", "short_name": "Orchestra",
        "start_url": "/", "display": "standalone",
        "background_color": "#0d1117", "theme_color": "#0d1117",
        "icons": [{"src": "data:image/svg+xml;base64," + __import__("base64").b64encode(
            b'<svg xmlns="http://www.w3.org/2000/svg" width="192" height="192">'
            b'<circle cx="96" cy="96" r="88" fill="#12457a"/>'
            b'<circle cx="96" cy="96" r="60" fill="#48b8ff"/>'
            b'<circle cx="96" cy="96" r="88" fill="none" stroke="#c9a24b" stroke-width="8"/>'
            b'</svg>').decode(),
            "sizes": "192x192", "type": "image/svg+xml"}]})

# ---------------------------------------------------------------------------
# Persistent store: projects + chat sessions
# ---------------------------------------------------------------------------
STORE = Path("orchestra_store.json")


def _load():
    if STORE.exists():
        try:
            return json.loads(STORE.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
    return {"projects": [{"id": "p1", "name": "mycs.app", "folder": ""}],
            "sessions": []}


def _save(db):
    STORE.write_text(json.dumps(db, ensure_ascii=False, indent=1),
                     encoding="utf-8")


db = _load()

TEXT_EXT = {".py", ".js", ".ts", ".jsx", ".tsx", ".json", ".md", ".txt",
            ".html", ".css", ".c", ".cpp", ".h", ".cs", ".java", ".go",
            ".rs", ".toml", ".yaml", ".yml", ".ini", ".cfg", ".sql", ".sh"}


def list_project_files(folder: str, limit: int = 300):
    out = []
    root = Path(folder)
    if not folder or not root.is_dir():
        return out
    skip = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist",
            "build", ".idea", ".vscode"}
    for p in root.rglob("*"):
        if len(out) >= limit:
            break
        if any(part in skip for part in p.parts):
            continue
        if p.is_file() and p.suffix.lower() in TEXT_EXT:
            try:
                rel = str(p.relative_to(root))
                out.append({"path": rel, "size": p.stat().st_size})
            except Exception:  # noqa: BLE001
                continue
    return out


def read_project_file(folder: str, rel: str, max_bytes: int = 16_000) -> str:
    root = Path(folder).resolve()
    target = (root / rel).resolve()
    if root not in target.parents and target != root:
        raise PermissionError("path escapes project folder")
    data = target.read_text(encoding="utf-8", errors="replace")
    return data[:max_bytes]


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en" dir="ltr" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#0d1117">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<link rel="manifest" href="/manifest.json">
<title>AI Orchestra</title>
<style>
  html[data-theme="dark"]{ --bg:#0d1117; --panel:#161b26; --panel2:#1c2230;
    --line:#263041; --text:#e8eef7; --muted:#8a99b0; --accent:#c9a24b;
    --accent2:#5cc8ff; --bubble-me:#1e2a44; --bubble-ai:#161b26; --star:#ffffff; }
  html[data-theme="light"]{ --bg:#f7f6f3; --panel:#ffffff; --panel2:#f2f0ea;
    --line:#e5e2da; --text:#2a2a28; --muted:#79736a; --accent:#b5893a;
    --accent2:#2f6db0; --bubble-me:#eef1f6; --bubble-ai:#ffffff; --star:#c9c2b4; }
  *{box-sizing:border-box}
  body{margin:0;height:100vh;display:flex;background:var(--bg);color:var(--text);
       font-family:"Segoe UI",Arial,sans-serif;overflow:hidden}
  #stars{position:fixed;inset:0;z-index:0;pointer-events:none}
  .app{position:relative;z-index:1;display:flex;width:100%;height:100vh}

  aside{width:252px;flex:none;background:var(--panel);border-right:1px solid var(--line);
        display:flex;flex-direction:column;padding:12px}
  .brand{display:flex;align-items:center;gap:10px;padding:4px 4px 14px}
  .logo{width:28px;height:28px;border-radius:50%;
        background:radial-gradient(circle at 40% 35%,#eaf7ff,#48b8ff 45%,#12457a);
        border:2px solid var(--accent)}
  .brand b{font-size:14px}
  .sideh{font-size:11px;color:var(--muted);text-transform:uppercase;
         letter-spacing:1px;margin:12px 4px 6px}
  .projrow{display:flex;gap:6px}
  select,input[type=text]{background:var(--panel2);color:var(--text);
     border:1px solid var(--line);border-radius:8px;padding:7px 10px;font-size:13px}
  #projSel{flex:1;min-width:0}
  .iconbtn{background:var(--panel2);color:var(--text);border:1px solid var(--line);
     border-radius:8px;padding:7px 10px;font-size:13px;cursor:pointer;font-family:inherit}
  .iconbtn:hover{border-color:var(--accent2)}
  .newchat{margin-top:8px;width:100%;text-align:left}
  #chatList{flex:1;overflow-y:auto;margin-top:6px;display:flex;
            flex-direction:column;gap:2px}
  .citem{display:flex;align-items:center;gap:6px;padding:8px 10px;border-radius:8px;
         font-size:13px;cursor:pointer;color:var(--muted)}
  .citem:hover{background:var(--panel2);color:var(--text)}
  .citem.on{background:var(--panel2);color:var(--text);border:1px solid var(--line)}
  .citem span{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .citem .x{opacity:0;font-size:12px}
  .citem:hover .x{opacity:.7}
  .conn{border-top:1px solid var(--line);padding-top:10px;margin-top:8px}
  .connitem{display:flex;align-items:center;gap:8px;font-size:12px;
            color:var(--muted);padding:5px 4px}
  .dot{width:7px;height:7px;border-radius:50%;background:var(--line)}
  .dot.ok{background:#42e0b0}
  .soon{margin-left:auto;font-size:10px;border:1px solid var(--line);
        border-radius:10px;padding:1px 7px}

  main{flex:1;display:flex;flex-direction:column;min-width:0}
  header{display:flex;align-items:center;gap:10px;padding:10px 18px;
         border-bottom:1px solid var(--line);background:var(--panel)}
  header .title{font-size:14px;font-weight:600}
  header .sub{color:var(--muted);font-size:11px}
  .spacer{margin-left:auto}
  .chips{display:flex;gap:5px;flex-wrap:wrap;max-width:300px}
  .chip{font-size:11px;color:var(--accent2);background:var(--panel2);
        border:1px solid var(--line);border-radius:20px;padding:2px 9px}
  .wrap{flex:1;overflow-y:auto;display:flex;justify-content:center}
  .col{width:100%;max-width:840px;display:flex;flex-direction:column}
  #hero{display:flex;flex-direction:column;align-items:center;padding:8px 0 0}
  #hero.hide{display:none}
  #orb{width:100%;height:420px;display:block}
  #hero .tag{color:var(--muted);font-size:13px;margin-top:-20px}
  #chat{width:100%;padding:24px 18px;display:flex;flex-direction:column;gap:16px}
  .msg{display:flex;gap:12px;align-items:flex-start;line-height:1.85;font-size:15px}
  .who{width:30px;height:30px;border-radius:8px;flex:none;display:flex;
       align-items:center;justify-content:center;font-size:12px;font-weight:600}
  .who.me{background:var(--bubble-me);color:var(--accent2)}
  .who.ai{background:var(--accent);color:#1a1300}
  .body{background:var(--bubble-ai);border:1px solid var(--line);border-radius:12px;
        padding:12px 16px;flex:1;white-space:pre-wrap;word-wrap:break-word;min-width:0}
  .msg.me .body{background:var(--bubble-me)}
  .meta{font-size:11px;color:var(--muted);margin-bottom:6px}
  pre{background:#04070f;border:1px solid #16233f;border-radius:10px;padding:12px;
      overflow-x:auto;font-size:13px;color:#dfeaff}
  code{font-family:Consolas,monospace}
  .typing{color:var(--muted);font-style:italic}
  footer{padding:10px 18px 14px;border-top:1px solid var(--line);
         background:var(--panel);display:flex;flex-direction:column;align-items:center}
  .attachbar{width:100%;max-width:840px;display:flex;gap:6px;flex-wrap:wrap;
             margin-bottom:6px}
  .fchip{font-size:11px;background:var(--panel2);border:1px solid var(--accent2);
         color:var(--accent2);border-radius:8px;padding:3px 8px;cursor:pointer}
  .inputrow{width:100%;max-width:840px;display:flex;gap:8px;align-items:flex-end}
  textarea{flex:1;resize:none;height:52px;max-height:180px;background:var(--panel2);
     color:var(--text);border:1px solid var(--line);border-radius:12px;
     padding:13px 14px;font-size:15px;font-family:inherit}
  .send{background:var(--accent);color:#1a1300;border:none;border-radius:12px;
        padding:0 20px;height:52px;font-size:15px;font-weight:600;cursor:pointer}
  .send:disabled{opacity:.5}
  .overlay{position:fixed;inset:0;background:rgba(0,0,0,.5);display:none;
           align-items:center;justify-content:center;z-index:20}
  .overlay.on{display:flex}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:14px;
        width:min(560px,92vw);max-height:84vh;overflow:auto;padding:22px}
  .card h2{margin:0 0 14px;font-size:16px}
  .set{display:flex;justify-content:space-between;align-items:center;
       padding:11px 0;border-bottom:1px solid var(--line);gap:12px}
  .set label{font-size:14px}
  .set .desc{font-size:11px;color:var(--muted)}
  .switch{position:relative;width:44px;height:24px;flex:none}
  .switch input{display:none}
  .slider{position:absolute;inset:0;background:var(--line);border-radius:20px;
          cursor:pointer;transition:.2s}
  .slider:before{content:"";position:absolute;width:18px;height:18px;left:3px;top:3px;
     background:#fff;border-radius:50%;transition:.2s}
  .switch input:checked+.slider{background:var(--accent)}
  .switch input:checked+.slider:before{transform:translateX(20px)}
  .prov{margin:12px 0}.prov h3{font-size:12px;color:var(--accent2);margin:0 0 8px}
  .mlist{display:flex;flex-wrap:wrap;gap:6px}
  .m{font-size:12px;background:var(--panel2);border:1px solid var(--line);
     border-radius:8px;padding:4px 9px}
  .m.sel{border-color:var(--accent);color:var(--accent)}
  .row{display:flex;justify-content:space-between;padding:6px 0;
       border-bottom:1px solid var(--line);font-size:13px}
  .row b{color:var(--accent)}
  #menuBtn{display:none}
  @media (max-width:768px){
    #menuBtn{display:inline-block}
    aside{position:fixed;left:0;top:0;bottom:0;z-index:15;
          transform:translateX(-100%);transition:.25s;box-shadow:4px 0 24px rgba(0,0,0,.4)}
    aside.open{transform:translateX(0)}
    #orb{height:300px}
    .chips{display:none}
    header{padding:10px 12px}
    footer{padding:8px 10px 12px}
    .inputrow{gap:6px}
    textarea{font-size:16px}
    #liveBtn{padding:7px 8px}
  }
  #sideShade{position:fixed;inset:0;background:rgba(0,0,0,.4);z-index:14;display:none}
  #sideShade.on{display:block}
  .flist{display:flex;flex-direction:column;gap:2px;max-height:50vh;overflow-y:auto}
  .fitem{display:flex;gap:8px;padding:7px 10px;border-radius:8px;font-size:13px;
         cursor:pointer;color:var(--muted)}
  .fitem:hover{background:var(--panel2);color:var(--text)}
  .fitem .sz{margin-left:auto;font-size:11px}
</style>
</head>
<body>
<canvas id="stars"></canvas>
<div class="app">
<aside>
  <div class="brand"><div class="logo"></div><b>AI Orchestra</b></div>

  <div class="sideh">Project</div>
  <div class="projrow">
    <select id="projSel"></select>
    <button class="iconbtn" id="projAdd" title="New project">＋</button>
  </div>

  <div class="sideh">Chats</div>
  <button class="iconbtn newchat" id="newBtn">＋ New chat</button>
  <div id="chatList"></div>

  <div class="conn">
    <div class="sideh" style="margin-top:0">Connections</div>
    <div class="connitem"><span class="dot ok"></span>Project folder
      <button class="iconbtn" id="folderBtn" style="margin-left:auto;padding:3px 8px;font-size:11px">Set</button></div>
    <div class="connitem"><span class="dot"></span>GitHub<span class="soon">soon</span></div>
    <div class="connitem"><span class="dot"></span>Google Drive<span class="soon">soon</span></div>
    <div class="connitem"><span class="dot"></span>Slack / Discord<span class="soon">soon</span></div>
  </div>
</aside>

<div id="sideShade"></div>
<main>
<header>
  <button class="iconbtn" id="menuBtn">☰</button>
  <div>
    <div class="title" id="chatTitle">New chat</div>
    <div class="sub" id="proj">mycs.app</div>
  </div>
  <div class="spacer"></div>
  <div class="chips" id="chips"></div>
  <button class="iconbtn" id="liveBtn" title="Live voice conversation">🎙 Live</button>
  <button class="iconbtn" id="setBtn">⚙ Settings</button>
</header>

<div class="wrap"><div class="col">
  <div id="hero">
    <canvas id="orb"></canvas>
    <div class="tag">Central core — the orchestra's brain. Click a node or type a message.</div>
  </div>
  <div id="chat"></div>
</div></div>

<footer>
  <div class="attachbar" id="attachbar"></div>
  <div class="inputrow">
    <button class="iconbtn" id="attachBtn" title="Attach project file" style="height:52px">📎</button>
    <button class="iconbtn" id="mediaBtn" title="Attach image or video" style="height:52px">🖼</button>
    <input type="file" id="mediaInput" accept="image/*,video/mp4,video/webm" multiple style="display:none">
    <button class="iconbtn" id="micBtn" title="Speak your message" style="height:52px">🎤</button>
    <textarea id="box" placeholder="Type a message... (Enter to send, Shift+Enter for a new line)"></textarea>
    <button class="send" id="send">Send</button>
  </div>
</footer>
</main>
</div>

<div class="overlay" id="setOverlay"><div class="card">
  <h2>Settings</h2>
  <div class="set"><div><label>Theme</label><div class="desc">Light or dark</div></div>
    <select id="theme"><option value="dark">Dark</option><option value="light">Light</option></select></div>
  <div class="set"><div><label>Default mode</label><div class="desc">How models are combined</div></div>
    <select id="mode"><option value="auto">Auto</option><option value="route">Fast routing</option>
      <option value="roles">Role team</option><option value="ensemble">Ensemble</option></select></div>
  <div class="set"><div><label>Memory</label><div class="desc">Remember the conversation</div></div>
    <span class="switch"><input type="checkbox" id="memory" checked><span class="slider"></span></span></div>
  <div class="set"><div><label>Auto-discover models</label><div class="desc">Always use the newest model</div></div>
    <span class="switch"><input type="checkbox" id="autoModels" checked><span class="slider"></span></span></div>
  <div class="set"><div><label>Voice language</label><div class="desc">For mic and spoken replies</div></div>
    <select id="voiceLang"><option value="en-US">English</option><option value="fa-IR">فارسی</option></select></div>
  <div class="set"><div><label>Speak replies</label><div class="desc">Read AI answers aloud</div></div>
    <span class="switch"><input type="checkbox" id="speak" checked><span class="slider"></span></span></div>
  <div style="display:flex;gap:10px;margin-top:16px">
    <button class="iconbtn" id="showModels">Show models</button>
    <button class="iconbtn" id="setClose" style="margin-left:auto">Close</button></div>
</div></div>

<div class="overlay" id="mOverlay"><div class="card">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <h2>Available models</h2>
    <div><button class="iconbtn" id="refreshBtn">🔄</button>
         <button class="iconbtn" id="mClose">Close</button></div></div>
  <div id="selected"></div><div id="allModels"></div>
</div></div>

<div class="overlay" id="fOverlay"><div class="card">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <h2>Attach project files</h2><button class="iconbtn" id="fClose">Close</button></div>
  <div class="desc" id="fHint" style="font-size:12px;color:var(--muted);margin-bottom:10px"></div>
  <div class="flist" id="fList"></div>
</div></div>

<script>
const chat=document.getElementById('chat'), box=document.getElementById('box'),
      send=document.getElementById('send');
const S={mode:'auto',memory:true,theme:'dark',autoModels:true,
         voiceLang:'en-US',speak:true};
try{Object.assign(S,JSON.parse(localStorage.getItem('orchS')||'{}'));}catch(e){}
function saveS(){localStorage.setItem('orchS',JSON.stringify(S));}
function applyS(){
  document.documentElement.setAttribute('data-theme',S.theme);
  theme.value=S.theme; mode.value=S.mode;
  memory.checked=S.memory; autoModels.checked=S.autoModels;
  voiceLang.value=S.voiceLang; speak.checked=S.speak;
}

let state={projects:[],sessions:[]}, curProj=null, curSess=null, attached=[];

function esc(s){return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}
function render(t){const p=t.split('```');let h='';
  for(let i=0;i<p.length;i++){ if(i%2===1){const b=p[i].replace(/^[a-zA-Z]*\n/,'');
    h+='<pre><code>'+esc(b)+'</code></pre>';} else h+=esc(p[i]); } return h;}
function bubble(cls,html,meta){
  const d=document.createElement('div');d.className='msg '+cls;
  d.innerHTML='<div class="who '+cls+'">'+(cls==='me'?'You':'AI')+'</div>'+
    '<div class="body">'+(meta?'<div class="meta">'+meta+'</div>':'')+html+'</div>';
  chat.appendChild(d);
  document.querySelector('.wrap').scrollTop=1e9;return d.querySelector('.body');
}

function project(){return state.projects.find(p=>p.id===curProj);}
function sessionsOf(p){return state.sessions.filter(s=>s.project_id===p);}

function renderSidebar(){
  const sel=document.getElementById('projSel');
  sel.innerHTML=state.projects.map(p=>'<option value="'+p.id+'">'+esc(p.name)+'</option>').join('');
  sel.value=curProj;
  document.getElementById('proj').textContent=project()?project().name:'';
  const L=document.getElementById('chatList');
  L.innerHTML='';
  sessionsOf(curProj).slice().reverse().forEach(s=>{
    const d=document.createElement('div');
    d.className='citem'+(s.id===curSess?' on':'');
    d.innerHTML='<span>'+esc(s.title||'Untitled')+'</span><span class="x">✕</span>';
    d.querySelector('span').onclick=()=>{loadSession(s.id);closeSide();};
    d.onclick=e=>{ if(!e.target.classList.contains('x')){loadSession(s.id);closeSide();} };
    d.querySelector('.x').onclick=async e=>{e.stopPropagation();
      await fetch('/api/session/'+s.id,{method:'DELETE'});await refresh(false);
      if(curSess===s.id){curSess=null;newChatUI();}renderSidebar();};
    L.appendChild(d);
  });
}
function newChatUI(){
  chat.innerHTML='';document.getElementById('hero').classList.remove('hide');
  document.getElementById('chatTitle').textContent='New chat';
  attached=[];renderAttach();
}
function loadSession(id){
  curSess=id;const s=state.sessions.find(x=>x.id===id);if(!s)return;
  document.getElementById('hero').classList.add('hide');
  document.getElementById('chatTitle').textContent=s.title||'Untitled';
  chat.innerHTML='';
  (s.messages||[]).forEach(m=>{
    if(m.role==='user') bubble('me',esc(m.content));
    else bubble('ai',render(m.content),m.meta||'');
  });
  renderSidebar();
}
async function refresh(pick=true){
  state=await (await fetch('/api/state')).json();
  if(!curProj||!project()) curProj=state.projects[0].id;
  if(pick&&!curSess){const ss=sessionsOf(curProj);if(ss.length)curSess=ss[ss.length-1].id;}
  renderSidebar();
}

document.getElementById('projSel').onchange=e=>{
  curProj=e.target.value;curSess=null;newChatUI();renderSidebar();};
document.getElementById('projAdd').onclick=async()=>{
  const name=prompt('Project name:');if(!name)return;
  const folder=prompt('Project folder path (optional, e.g. C:\\Users\\you\\myproject):')||'';
  const r=await(await fetch('/api/project',{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({name,folder})})).json();
  await refresh(false);curProj=r.id;curSess=null;newChatUI();renderSidebar();};
document.getElementById('folderBtn').onclick=async()=>{
  const p=project();if(!p)return;
  const folder=prompt('Folder path for "'+p.name+'":',p.folder||'');
  if(folder===null)return;
  await fetch('/api/project/'+p.id,{method:'POST',
    headers:{'Content-Type':'application/json'},body:JSON.stringify({folder})});
  await refresh(false);renderSidebar();};

document.getElementById('newBtn').onclick=()=>{curSess=null;newChatUI();renderSidebar();closeSide();};

// mobile sidebar
const sideEl=document.querySelector('aside'),shade=document.getElementById('sideShade');
function closeSide(){sideEl.classList.remove('open');shade.classList.remove('on');}
menuBtn.onclick=()=>{sideEl.classList.toggle('open');
  shade.classList.toggle('on',sideEl.classList.contains('open'));};
shade.onclick=closeSide;

// attach files
function renderAttach(){
  document.getElementById('attachbar').innerHTML=attached.map(f=>
    '<span class="fchip" title="click to remove" onclick="rmAttach(\''+f+'\')">📄 '+esc(f)+'</span>').join('');
}
window.rmAttach=f=>{attached=attached.filter(x=>x!==f);renderAttach();};

// media (images/videos)
let media=[];
function renderMedia(){
  const bar=document.getElementById('attachbar');
  bar.querySelectorAll('.mchip').forEach(e=>e.remove());
  media.forEach((m,i)=>{
    const s=document.createElement('span');s.className='fchip mchip';
    s.title='click to remove';
    s.innerHTML=(m.kind==='image'
      ?'<img src="'+m.dataurl+'" style="height:26px;border-radius:4px;vertical-align:middle;margin-right:5px">'
      :'🎬 ')+esc(m.name);
    s.onclick=()=>{media.splice(i,1);renderMedia();};
    bar.appendChild(s);});
}
mediaBtn.onclick=()=>mediaInput.click();
mediaInput.onchange=()=>{
  [...mediaInput.files].forEach(f=>{
    const isVid=f.type.startsWith('video');
    if(isVid&&f.size>15*1024*1024){alert(f.name+': video too large (max 15 MB)');return;}
    if(!isVid&&f.size>8*1024*1024){alert(f.name+': image too large (max 8 MB)');return;}
    const rd=new FileReader();
    rd.onload=()=>{media.push({name:f.name,mime:f.type,
      kind:isVid?'video':'image',dataurl:rd.result});renderMedia();};
    rd.readAsDataURL(f);});
  mediaInput.value='';
};
document.getElementById('attachBtn').onclick=async()=>{
  const p=project();
  const hint=document.getElementById('fHint');
  document.getElementById('fOverlay').classList.add('on');
  if(!p||!p.folder){hint.textContent='No folder set for this project. Use "Set" next to Project folder in the sidebar.';
    document.getElementById('fList').innerHTML='';return;}
  hint.textContent=p.folder;
  const files=await(await fetch('/api/files?project_id='+p.id)).json();
  document.getElementById('fList').innerHTML=files.length?files.map(f=>
    '<div class="fitem" data-p="'+esc(f.path)+'">📄 <span>'+esc(f.path)+
    '</span><span class="sz">'+(f.size/1024).toFixed(1)+' KB</span></div>').join('')
    :'<div class="desc">No readable files found.</div>';
  document.querySelectorAll('.fitem').forEach(el=>el.onclick=()=>{
    const f=el.getAttribute('data-p');
    if(!attached.includes(f)&&attached.length<4)attached.push(f);
    renderAttach();document.getElementById('fOverlay').classList.remove('on');});
};
document.getElementById('fClose').onclick=()=>document.getElementById('fOverlay').classList.remove('on');

async function ask(){
  const text=box.value.trim();if(!text&&!media.length)return;
  box.value='';send.disabled=true;
  document.getElementById('hero').classList.add('hide');
  let meHtml=esc(text||'(media)');
  media.forEach(m=>{ if(m.kind==='image')
    meHtml+='<br><img src="'+m.dataurl+'" style="max-width:220px;border-radius:8px;margin-top:6px">';
    else meHtml+='<br>🎬 '+esc(m.name); });
  bubble('me',meHtml);
  const wait=bubble('ai','<span class="typing">Thinking…</span>');
  const sendMedia=media;media=[];renderMedia();
  try{
    const r=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({prompt:text||'Describe this.',mode:S.mode,use_memory:S.memory,
        session_id:curSess,project_id:curProj,files:attached,
        media:sendMedia.map(m=>({name:m.name,mime:m.mime,kind:m.kind,dataurl:m.dataurl}))})});
    const d=await r.json();
    if(d.ok){
      wait.innerHTML='<div class="meta">'+d.mode+' · '+(d.contributors||[]).join(' , ')+'</div>'+render(d.answer);
      curSess=d.session_id;await refresh(false);renderSidebar();
      document.getElementById('chatTitle').textContent=
        (state.sessions.find(s=>s.id===curSess)||{}).title||'Chat';
      speakOut(d.answer);
    } else wait.innerHTML='<div class="meta">error</div>'+esc(d.error||'');
  }catch(e){wait.innerHTML='connection error: '+esc(String(e));}
  attached=[];renderAttach();
  send.disabled=false;box.focus();
}
send.onclick=ask;
box.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();ask();}});

// settings + models
const setOv=document.getElementById('setOverlay'),mOv=document.getElementById('mOverlay');
setBtn.onclick=()=>setOv.classList.add('on');
setClose.onclick=()=>setOv.classList.remove('on');
setOv.onclick=e=>{if(e.target===setOv)setOv.classList.remove('on');};
theme.onchange=e=>{S.theme=e.target.value;
  document.documentElement.setAttribute('data-theme',S.theme);saveS();};
mode.onchange=e=>{S.mode=e.target.value;saveS();};
memory.onchange=e=>{S.memory=e.target.checked;saveS();};
autoModels.onchange=async e=>{S.autoModels=e.target.checked;saveS();
  if(S.autoModels)await fetch('/api/refresh_models',{method:'POST'});};
voiceLang.onchange=e=>{S.voiceLang=e.target.value;saveS();};
speak.onchange=e=>{S.speak=e.target.checked;saveS();};

// ===== voice: mic input + spoken replies + live conversation loop =====
let recog=null,voiceLoop=false,speaking=false;
function getRecog(){
  if(recog)return recog;
  const SR=window.SpeechRecognition||window.webkitSpeechRecognition;
  if(!SR)return null;
  recog=new SR();recog.interimResults=false;recog.maxAlternatives=1;
  recog.onresult=e=>{const t=e.results[0][0].transcript;
    if(t.trim()){box.value=t;ask();}};
  recog.onerror=()=>{};
  recog.onend=()=>{if(voiceLoop&&!speaking){try{recog.start();}catch(e){}}};
  return recog;
}
micBtn.onclick=()=>{
  const r=getRecog();
  if(!r){alert('Voice input needs Chrome or Edge.');return;}
  r.lang=S.voiceLang;try{r.start();}catch(e){}
  micBtn.style.borderColor='var(--accent)';
  setTimeout(()=>micBtn.style.borderColor='',4000);
};
liveBtn.onclick=()=>{
  voiceLoop=!voiceLoop;
  liveBtn.style.borderColor=voiceLoop?'var(--accent)':'';
  liveBtn.textContent=voiceLoop?'🎙 Live ●':'🎙 Live';
  if(voiceLoop){const r=getRecog();
    if(!r){alert('Voice needs Chrome or Edge.');voiceLoop=false;return;}
    r.lang=S.voiceLang;try{r.start();}catch(e){}}
  else if(recog){try{recog.stop();}catch(e){} speechSynthesis.cancel();}
};
function speakOut(text){
  if(!S.speak&&!voiceLoop)return;
  const clean=text.replace(/```[\s\S]*?```/g,' (code block) ')
                  .replace(/[#*_`>]/g,'').slice(0,800);
  if(!clean.trim())return;
  speechSynthesis.cancel();
  const u=new SpeechSynthesisUtterance(clean);
  u.lang=S.voiceLang;speaking=true;
  u.onend=()=>{speaking=false;
    if(voiceLoop){try{getRecog().start();}catch(e){}}};
  u.onerror=()=>{speaking=false;};
  speechSynthesis.speak(u);
}
const taskEn={reasoning:'Reasoning',coding:'Coding',fast:'Fast',default:'Default'};
function renderModels(data){
  if(!data.ok){allModels.innerHTML='error: '+esc(data.error||'');return;}
  const sel=data.routes||{},ids=new Set();let s='<div class="prov"><h3>Current selection</h3>';
  for(const t in sel){const f=sel[t][0]||[];ids.add(f[1]||'');
    s+='<div class="row"><span>'+(taskEn[t]||t)+'</span><b>'+esc(f[1]||'-')+'</b></div>';}
  selected.innerHTML=s+'</div>';
  const disc=data.discovered||{};let h='';
  for(const p in disc){const it=disc[p]||[];
    h+='<div class="prov"><h3>'+p+' ('+it.length+')</h3><div class="mlist">'+
    it.map(m=>'<span class="m'+(ids.has(m.id)?' sel':'')+'">'+esc(m.id)+'</span>').join('')+'</div></div>';}
  allModels.innerHTML=h||'no models';
}
async function loadModels(refresh){
  allModels.innerHTML='<div class="typing">loading…</div>';
  const r=await fetch(refresh?'/api/refresh_models':'/api/models',{method:refresh?'POST':'GET'});
  renderModels(await r.json());
}
showModels.onclick=()=>{mOv.classList.add('on');loadModels(false);};
mClose.onclick=()=>mOv.classList.remove('on');
refreshBtn.onclick=()=>loadModels(true);
mOv.onclick=e=>{if(e.target===mOv)mOv.classList.remove('on');};

fetch('/api/providers').then(r=>r.json()).then(list=>{
  chips.innerHTML=list.length?list.map(p=>'<span class="chip">'+p+'</span>').join('')
    :'<span class="chip">no keys set</span>';});

// ===== starfield background =====
(function(){
  const cv=document.getElementById('stars'),ctx=cv.getContext('2d');
  let stars=[];
  function size(){cv.width=innerWidth;cv.height=innerHeight;
    stars=Array.from({length:Math.floor(innerWidth*innerHeight/6500)},()=>({
      x:Math.random()*cv.width,y:Math.random()*cv.height,
      r:Math.random()*1.3+0.2,p:Math.random()*Math.PI*2,
      v:0.008+Math.random()*0.012}));}
  size();addEventListener('resize',size);
  function css(n){return getComputedStyle(document.documentElement).getPropertyValue(n).trim();}
  function draw(){
    ctx.clearRect(0,0,cv.width,cv.height);
    const col=css('--star')||'#fff';
    for(const s of stars){s.p+=s.v;
      const a=0.25+0.55*Math.abs(Math.sin(s.p));
      ctx.globalAlpha=a;ctx.fillStyle=col;
      ctx.beginPath();ctx.arc(s.x,s.y,s.r,0,7);ctx.fill();}
    ctx.globalAlpha=1;requestAnimationFrame(draw);
  }
  draw();
})();

// ===== orbital core (slow) =====
(function(){
  const cv=document.getElementById('orb');if(!cv)return;const ctx=cv.getContext('2d');
  const DPR=Math.min(window.devicePixelRatio||1,2);let W=0,H=0;
  function size(){W=cv.clientWidth;H=420;cv.width=W*DPR;cv.height=H*DPR;
    ctx.setTransform(DPR,0,0,DPR,0,0);}
  size();addEventListener('resize',size);
  const nodes=[
    {l:'Reasoning',c:'#ffb23e',r:1.0,a:0.0,s:1.0,q:'Analyze a problem step by step'},
    {l:'Memory',c:'#ffb23e',r:1.0,a:0.9,s:1.0,q:'What do you remember from earlier?'},
    {l:'Self-Debug',c:'#42e0b0',r:0.82,a:1.9,s:1.25,q:'Run this code and fix its errors'},
    {l:'Detection',c:'#42e0b0',r:0.82,a:3.0,s:1.25,q:'Is this mouse behavior suspicious for cheating?'},
    {l:'Physics',c:'#5cc8ff',r:1.15,a:0.5,s:0.8,q:'Explain the physics model of mouse movement'},
    {l:'Telemetry',c:'#5cc8ff',r:1.15,a:2.2,s:0.8,q:'Analyze this telemetry data'},
    {l:'Coding',c:'#8f8bff',r:1.3,a:1.2,s:0.62,q:'Write a Python function to smooth mouse movement'},
    {l:'Models',c:'#8f8bff',r:1.3,a:4.4,s:0.62,q:'Which models do I have access to?'},
    {l:'Planner',c:'#ffb23e',r:0.95,a:5.0,s:1.05,q:'Give me a roadmap for the project'}
  ];
  let t=0,hover=-1;
  cv.addEventListener('mousemove',e=>{const b=cv.getBoundingClientRect(),
    mx=e.clientX-b.left,my=e.clientY-b.top;hover=-1;
    for(let i=0;i<nodes.length;i++){const n=nodes[i];
      if(n._x&&Math.hypot(mx-n._x,my-n._y)<24){hover=i;break;}}
    cv.style.cursor=hover>=0?'pointer':'default';});
  cv.addEventListener('click',()=>{if(hover>=0){box.value=nodes[hover].q;box.focus();}});
  function draw(){
    t+=0.0016;
    ctx.clearRect(0,0,W,H);const cx=W/2,cy=H/2,base=Math.min(W,H)*0.36;
    for(let i=0;i<nodes.length;i++){const n=nodes[i],ang=n.a+t*n.s,
      x=cx+Math.cos(ang)*base*n.r,y=cy+Math.sin(ang)*base*n.r*0.6;n._x=x;n._y=y;
      ctx.strokeStyle=n.c+(hover===i?'99':'44');ctx.lineWidth=hover===i?1.6:0.7;
      ctx.beginPath();ctx.moveTo(cx,cy);
      ctx.quadraticCurveTo(cx+(x-cx)*0.5-(y-cy)*0.12,cy+(y-cy)*0.5+(x-cx)*0.12,x,y);
      ctx.stroke();}
    const pulse=1+Math.sin(t*3)*0.05;
    const g=ctx.createRadialGradient(cx,cy,4,cx,cy,56*pulse);
    g.addColorStop(0,'#eaf7ff');g.addColorStop(.35,'#48b8ff');
    g.addColorStop(1,'rgba(20,80,160,0)');
    ctx.fillStyle=g;ctx.beginPath();ctx.arc(cx,cy,56*pulse,0,7);ctx.fill();
    ctx.strokeStyle='#ffcf5e';ctx.lineWidth=2.2;
    ctx.beginPath();ctx.arc(cx,cy,31*pulse,0,7);ctx.stroke();
    ctx.fillStyle='#ffcf5e';ctx.font='600 12px sans-serif';ctx.textAlign='center';
    ctx.fillText('CORE',cx,cy+4);
    for(let i=0;i<nodes.length;i++){const n=nodes[i],x=n._x,y=n._y,
      rr=hover===i?9:6.5;
      const ng=ctx.createRadialGradient(x,y,1,x,y,15);
      ng.addColorStop(0,n.c);ng.addColorStop(1,'rgba(0,0,0,0)');
      ctx.fillStyle=ng;ctx.beginPath();ctx.arc(x,y,15,0,7);ctx.fill();
      ctx.fillStyle=n.c;ctx.beginPath();ctx.arc(x,y,rr,0,7);ctx.fill();
      ctx.fillStyle=hover===i?'#fff':'#cfe0f5';
      ctx.font=(hover===i?'600 ':'400 ')+'13px sans-serif';
      ctx.textAlign=x<cx?'end':'start';ctx.fillText(n.l,x+(x<cx?-11:11),y+4);}
    requestAnimationFrame(draw);
  }
  draw();
})();

applyS();refresh().then(()=>{if(curSess)loadSession(curSess);});
box.focus();
</script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return Response(INDEX_HTML, mimetype="text/html; charset=utf-8")


@app.route("/api/state")
def api_state():
    return jsonify(db)


@app.route("/api/project", methods=["POST"])
def api_project_new():
    data = request.get_json(force=True, silent=True) or {}
    pid = "p" + uuid.uuid4().hex[:8]
    db["projects"].append({"id": pid, "name": data.get("name", "Untitled"),
                           "folder": data.get("folder", "")})
    _save(db)
    return jsonify({"ok": True, "id": pid})


@app.route("/api/project/<pid>", methods=["POST"])
def api_project_edit(pid):
    data = request.get_json(force=True, silent=True) or {}
    for p in db["projects"]:
        if p["id"] == pid:
            if "folder" in data:
                p["folder"] = data["folder"]
            if "name" in data:
                p["name"] = data["name"]
    _save(db)
    return jsonify({"ok": True})


@app.route("/api/session/<sid>", methods=["DELETE"])
def api_session_del(sid):
    db["sessions"] = [s for s in db["sessions"] if s["id"] != sid]
    _save(db)
    return jsonify({"ok": True})


@app.route("/api/files")
def api_files():
    pid = request.args.get("project_id", "")
    proj = next((p for p in db["projects"] if p["id"] == pid), None)
    if not proj:
        return jsonify([])
    return jsonify(list_project_files(proj.get("folder", "")))


@app.route("/api/providers")
def providers():
    return jsonify(orch.router.available_providers())


@app.route("/api/models")
def models():
    if not orch.discovered:
        try:
            orch.refresh_models()
        except Exception as e:  # noqa: BLE001
            return jsonify({"ok": False, "error": str(e)})
    return jsonify({"ok": True, "discovered": orch.discovered,
                    "routes": {k: [list(x) for x in v]
                               for k, v in orch.router.routes.items()}})


@app.route("/api/refresh_models", methods=["POST"])
def refresh_models():
    try:
        orch.refresh_models()
        return jsonify({"ok": True, "discovered": orch.discovered,
                        "routes": {k: [list(x) for x in v]
                                   for k, v in orch.router.routes.items()}})
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)})


@app.route("/api/ask", methods=["POST"])
def ask():
    data = request.get_json(force=True, silent=True) or {}
    prompt = (data.get("prompt") or "").strip()
    mode = data.get("mode", "auto")
    use_memory = bool(data.get("use_memory", True))
    sid = data.get("session_id")
    pid = data.get("project_id") or (db["projects"][0]["id"] if db["projects"] else "")
    files = data.get("files") or []
    media = data.get("media") or []
    if not prompt and not media:
        return jsonify({"ok": False, "error": "Empty message."})

    proj = next((p for p in db["projects"] if p["id"] == pid), None)
    sess = next((s for s in db["sessions"] if s["id"] == sid), None)
    if sess is None:
        sess = {"id": "s" + uuid.uuid4().hex[:10], "project_id": pid,
                "title": prompt[:48], "messages": [], "created": time.time()}
        db["sessions"].append(sess)

    # attach project files as context
    ctx = ""
    if proj and proj.get("folder") and files:
        parts = []
        for rel in files[:4]:
            try:
                content = read_project_file(proj["folder"], rel)
                parts.append(f"--- FILE: {rel} ---\n{content}")
            except Exception as e:  # noqa: BLE001
                parts.append(f"--- FILE: {rel} (unreadable: {e}) ---")
        ctx = "Project files attached by the user:\n" + "\n\n".join(parts) + "\n\n---\n"

    # per-session short-term memory
    orch.project = proj["name"] if proj else "default"
    orch.history = [{"role": m["role"], "content": m["content"]}
                    for m in sess["messages"]]
    try:
        if media:
            images, videos = [], []
            for m in media:
                dataurl = m.get("dataurl", "")
                if "," not in dataurl:
                    continue
                head, b64 = dataurl.split(",", 1)
                mime = m.get("mime") or head.split(":", 1)[-1].split(";")[0]
                item = {"mime": mime, "b64": b64}
                (videos if m.get("kind") == "video" else images).append(item)
            res = orch.ask_media(ctx + prompt, images=images, videos=videos)
        else:
            res = orch.ask(ctx + prompt, mode=Mode(mode), use_memory=use_memory)
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": f"{type(e).__name__}: {e}"})

    meta = f"{res.mode} · " + " , ".join(res.contributors)
    sess["messages"].append({"role": "user", "content": prompt})
    sess["messages"].append({"role": "assistant", "content": res.answer,
                             "meta": meta})
    _save(db)
    return jsonify({"ok": True, "answer": res.answer, "mode": res.mode,
                    "contributors": res.contributors, "session_id": sess["id"]})


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    host = os.getenv("HOST", "127.0.0.1")
    if host == "127.0.0.1":  # اجرای محلی: مرورگر را باز کن
        import threading, webbrowser
        url = f"http://127.0.0.1:{port}"
        print("AI Orchestra opening in browser:", url)
        print("Stop with: Ctrl+C")
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host=host, port=port, debug=False)
