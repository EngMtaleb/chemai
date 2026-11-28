"""Shared pieces of the project pages: the question panel and its charts.

The pages themselves are built by build_console.py.
"""
import html, json, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = "https://engmtaleb.github.io/chemai/"
e = html.escape

CSS = """
:root{--ink:#13252E;--paper:#F4F7F6;--white:#FFFFFF;--line:#D2DEE1;--muted:#4F646D;--teal:#0C7383;--teal-soft:#E2EFF0;
--amber:#9C6414;--bar:#B9C6CB;--f:"Archivo",system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif}
*{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{background:var(--paper);color:var(--ink);font:400 18px/1.6 var(--f);font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased}
a{color:var(--teal);text-underline-offset:3px}a:hover{color:var(--ink)}
:focus-visible{outline:3px solid var(--teal);outline-offset:3px;border-radius:4px}
.wrap{width:min(1120px,100% - 32px);margin:0 auto}
.bar{display:flex;align-items:center;justify-content:space-between;gap:16px;padding:22px 0}
.brand{display:flex;align-items:center;gap:12px;text-decoration:none;color:var(--ink)}
.mark{width:36px;height:36px;border:2px solid var(--ink);border-radius:50%;display:grid;place-items:center;font:700 13px var(--f);font-stretch:112%}
.brand span{font-weight:600;font-stretch:108%}
.bar nav{display:flex;gap:22px;font-size:16px}
.bar nav a{color:var(--muted);text-decoration:none}.bar nav a:hover{color:var(--ink)}
.hero{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.05fr);gap:48px;align-items:center;padding:36px 0 56px}
.num{font-weight:600;color:var(--muted);font-size:16px;margin-bottom:8px}
h1{font-weight:680;font-stretch:116%;font-size:clamp(38px,5.4vw,60px);line-height:1.02;letter-spacing:-.02em;margin-bottom:22px}
.lede{font-size:20px;line-height:1.55;color:var(--muted);max-width:34em;margin-bottom:30px}
.lede b{color:var(--ink);font-weight:600}
.actions{display:flex;flex-wrap:wrap;gap:12px}
.btn{display:inline-flex;align-items:center;font:600 16px var(--f);padding:13px 20px;border-radius:6px;text-decoration:none;border:2px solid var(--ink);color:var(--ink)}
.btn.primary{background:var(--ink);color:var(--white)}
.btn.primary:hover{background:var(--teal);border-color:var(--teal);color:var(--white)}
.btn:hover{border-color:var(--teal);color:var(--teal)}
.pid{width:100%;height:auto;display:block}.pid text{font-family:var(--f)}
.link-dots circle{fill:var(--paper);stroke:var(--teal);stroke-width:1.6}
@media (prefers-reduced-motion:no-preference){.draw{stroke-dasharray:var(--len);stroke-dashoffset:var(--len);animation:draw 1.1s .3s ease-out forwards}
.appear{opacity:0;animation:appear .5s 1.3s ease-out forwards}@keyframes draw{to{stroke-dashoffset:0}}@keyframes appear{to{opacity:1}}}
.split{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,.8fr);gap:44px;align-items:center}
.split .intro:last-child{margin-bottom:0}.cap{font-size:14px;color:var(--muted);margin-top:8px}
.cover{display:block;border-radius:10px;overflow:hidden;border:1px solid var(--line);background:var(--white)}
.cover img{display:block;width:100%;height:auto}
section{padding:60px 0;border-top:1px solid var(--line)}
h2{font-weight:660;font-stretch:112%;font-size:clamp(28px,3.4vw,38px);line-height:1.1;letter-spacing:-.01em;margin-bottom:18px}
.intro{color:var(--muted);max-width:42em;margin-bottom:30px}
h3{font-weight:650;font-stretch:108%;font-size:21px;line-height:1.25;margin-bottom:10px}
.group{font-weight:600;color:var(--muted);font-size:16px;margin:26px 0 12px}
.group:first-of-type{margin-top:0}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:14px}
.card{background:var(--white);border:1px solid var(--line);border-radius:10px;padding:22px}
.card .q{font-weight:600;font-size:16px;line-height:1.35;min-height:2.7em;margin-bottom:14px}
.card .big{font-weight:320;font-stretch:116%;font-size:33px;line-height:1.1;letter-spacing:-.02em;white-space:nowrap}
.card .what{margin-top:8px;font-size:16px;line-height:1.45}
.card .sub{margin-top:8px;font-size:14px;color:var(--muted);line-height:1.45}
.pair{display:grid;gap:8px;margin-top:16px}
.pair div{display:grid;grid-template-columns:1fr auto;gap:2px 10px;font-size:14px;color:var(--muted)}
.pair i{grid-column:1 / -1;display:block;height:8px;border-radius:0 4px 4px 0;background:var(--bar)}
.pair .ours{color:var(--ink);font-weight:600}.pair .ours i{background:var(--teal)}
.explorer{background:var(--white);border:1px solid var(--line);border-radius:10px;padding:26px;margin-top:26px}
.explorer h3{margin-bottom:4px}.explorer .hint{font-size:15px;color:var(--muted);margin-bottom:16px}
.tabs{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:22px}
.tab{font:600 15px var(--f);padding:9px 14px;border-radius:6px;border:1.5px solid var(--line);background:var(--paper);color:var(--ink);cursor:pointer}
.tab:hover{border-color:var(--teal);color:var(--teal)}
.tab[aria-selected="true"]{background:var(--ink);border-color:var(--ink);color:var(--white)}
.view-title{font-weight:650;font-stretch:108%;font-size:21px;line-height:1.25}
.view-unit{font-size:15px;color:var(--muted);margin:2px 0 18px}
.rows{display:grid;gap:10px}
.row{display:grid;grid-template-columns:minmax(120px,240px) minmax(0,1fr);gap:14px;align-items:center;padding:3px 6px;margin:0 -6px;border-radius:6px;cursor:default}
.row:hover,.row:focus{background:var(--paper);outline:none}
.row .lab{font-size:15.5px;line-height:1.3;color:var(--muted)}
.row .track{display:flex;align-items:center;gap:10px;min-width:0}
.row .fill{height:18px;border-radius:0 4px 4px 0;background:var(--bar);width:0;transition:width .7s cubic-bezier(.2,.7,.2,1);flex:0 0 auto;max-width:calc(100% - 84px)}
.row .val{font-size:16px;font-weight:500;white-space:nowrap}
.row.ours .lab{color:var(--ink);font-weight:600}.row.ours .fill{background:var(--teal)}.row.ours .val{font-weight:700}
.row.other .fill{background:#8FB9C0}
.say{margin-top:18px;padding:13px 16px;border-radius:6px;background:var(--teal-soft);font-size:16px;line-height:1.5;min-height:3.2em}
.view-note{margin-top:12px;font-size:14.5px;color:var(--muted);max-width:58em}
.legend{display:flex;flex-wrap:wrap;gap:6px 20px;font-size:14px;color:var(--muted);margin-top:14px}
.legend i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:6px;vertical-align:-1px}

.qx{background:var(--white);border:1px solid var(--line);border-radius:12px;padding:28px;margin-top:8px}
.qx .tabs{margin-bottom:26px}
.qx .tab{display:flex;flex-direction:column;align-items:flex-start;text-align:left;gap:2px;padding:10px 14px;min-width:150px;flex:1 1 150px}
.qx .tab small{font-weight:500;font-size:13px;color:var(--muted)}
.qx .tab[aria-selected="true"] small{color:#C9D8DC}
.qhead{display:grid;grid-template-columns:auto minmax(0,1fr);gap:18px;align-items:start;margin-bottom:26px}
.qbadge{width:54px;height:54px;border-radius:50%;border:2px solid var(--teal);color:var(--teal);display:grid;place-items:center;font:700 15px var(--f)}
.qtext{font-weight:660;font-stretch:110%;font-size:clamp(24px,2.6vw,31px);line-height:1.15;letter-spacing:-.01em}
.qwhy{color:var(--muted);margin-top:8px;max-width:46em}
.steps{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.15fr);gap:18px}
.step{border:1px solid var(--line);border-radius:10px;padding:20px;background:var(--paper);min-width:0}
.step.wide{grid-column:1 / -1;background:var(--white)}
.step h4{font:600 14px var(--f);letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin-bottom:12px;display:flex;align-items:center;gap:10px}
.step h4 b{width:24px;height:24px;border-radius:50%;background:var(--ink);color:var(--white);display:grid;place-items:center;font-size:13px;letter-spacing:0}
.src{font-weight:600;font-size:17px;line-height:1.35}.srcnote{font-size:15px;color:var(--muted);margin-top:4px}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
.chip2{background:var(--white);border:1px solid var(--line);border-radius:6px;padding:6px 10px;font-size:14.5px}.chip2 b{font-weight:700;margin-right:5px}
.matrix{display:flex;flex-wrap:wrap;gap:3px;margin-top:16px}
.matrix i{width:9px;height:9px;border-radius:50%;background:var(--bar)}.matrix i.on{background:var(--teal)}
.mkey{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:14px;color:var(--muted);margin-top:10px}
.mkey i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}
.flow{display:grid;gap:0}
.blk{border-radius:8px;padding:11px 14px;border:1.5px solid var(--line);background:var(--white);font-size:15.5px;line-height:1.4;opacity:0;transform:translateY(6px);transition:opacity .45s,transform .45s}
.blk.in{opacity:1;transform:none}
.blk b{display:block;font-weight:650;font-size:16px}
.blk .kind{float:right;font:600 11.5px var(--f);letter-spacing:.06em;text-transform:uppercase;padding:2px 7px;border-radius:4px;margin-left:8px}
.blk.data{border-style:dashed}.blk.data .kind{background:var(--paper);color:var(--muted)}
.blk.physics{border-color:var(--ink)}.blk.physics .kind{background:var(--ink);color:var(--white)}
.blk.ai{border-color:var(--teal);background:var(--teal-soft)}.blk.ai .kind{background:var(--teal);color:var(--white)}
.blk.out{background:var(--ink);border-color:var(--ink);color:var(--white)}.blk.out .kind{background:var(--white);color:var(--ink)}
.arrow{height:20px;display:grid;place-items:center;color:var(--muted)}
.arrow svg{width:14px;height:20px}
.rtitle{font-weight:650;font-stretch:108%;font-size:21px;line-height:1.25}
.runit{font-size:15px;color:var(--muted);margin:2px 0 14px}
.chart{width:100%;height:auto;display:block;overflow:visible}
.chart text{font-family:var(--f)}
.chart .hit{cursor:pointer}
.chart .pt{transition:r .15s}
.qx .say{margin-top:14px}
.keys{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:14px;color:var(--muted);margin-top:12px}
.keys i{display:inline-block;width:14px;height:4px;border-radius:2px;margin-right:6px;vertical-align:3px}
.keys i.o{width:10px;height:10px;border-radius:50%;vertical-align:-1px}
.cols{display:grid;grid-template-columns:repeat(3,minmax(0,1fr))}
.col{padding:0 28px}.col:first-child{padding-left:0}.col:last-child{padding-right:0}
.col+.col{border-left:1px solid var(--line)}
.col p,.col li{font-size:17px}.col ul{list-style:none}.col li+li{margin-top:10px}
.col li b{font-weight:600}
.limits{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:16px 44px;list-style:none}
.limits li{padding-left:22px;position:relative;max-width:32em}
.limits li::before{content:"";position:absolute;left:0;top:.62em;width:10px;height:2px;background:var(--amber)}
.limits b{font-weight:600}
.links{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px 36px}
.links a,.links span{display:block;padding:14px 0;border-bottom:1px solid var(--line);text-decoration:none;color:var(--ink);font-weight:600}
.links small{display:block;font-weight:400;color:var(--muted);font-size:15px}
.links a:hover{color:var(--teal)}.links .soon{color:var(--muted)}
footer{padding:40px 0 56px;color:var(--muted);font-size:15px;border-top:1px solid var(--line)}
footer p+p{margin-top:8px}
@media (max-width:900px){
.hero,.split{grid-template-columns:1fr;gap:28px}.hero{padding-top:18px}
.cols{grid-template-columns:1fr;gap:30px}.col,.col:first-child,.col:last-child{padding:0}
.col+.col{border-left:0;border-top:1px solid var(--line);padding-top:28px}
.row{grid-template-columns:1fr;gap:2px}.explorer{padding:18px}.steps{grid-template-columns:1fr}.qx{padding:16px}.qhead{grid-template-columns:1fr}
.limits,.links{grid-template-columns:1fr}.bar nav{display:none}section{padding:46px 0}}
"""

def rich(s):
    """**bold** only; everything else escaped."""
    out, on = [], False
    for i, part in enumerate(s.split("**")):
        out.append(("<b>%s</b>" if i % 2 else "%s") % e(part))
    return "".join(out)

def card(c):
    h = '<div class="card">'
    if c.get("q"): h += '<p class="q">%s</p>' % e(c["q"])
    h += '<div class="big">%s</div><p class="what">%s</p>' % (e(c["big"]), rich(c["what"]))
    if c.get("pair"):
        (cl, cv), (ol, ov) = c["pair"]
        top = max(cv, ov)
        h += ('<div class="pair"><div><span>%s</span><span>%s</span><i style="width:%.1f%%"></i></div>'
              '<div class="ours"><span>%s</span><span>%s</span><i style="width:%.1f%%"></i></div></div>'
              % (e(cl), e(c.get("fmt", "%s") % cv), 100 * cv / top, e(ol), e(c.get("fmt", "%s") % ov), 100 * ov / top))
    if c.get("sub"): h += '<p class="sub">%s</p>' % rich(c["sub"])
    return h + "</div>"

def link(l):
    small = "<small>%s</small>" % e(l["note"]) if l.get("note") else ""
    if not l.get("href"):
        return '<span class="soon">%s%s</span>' % (e(l["label"]), small)
    return '<a href="%s">%s%s</a>' % (e(l["href"]), e(l["label"]), small)

JS = r"""
<script>
document.querySelectorAll(".explorer").forEach(function(box){
  var views=JSON.parse(box.querySelector("script[type='application/json']").textContent);
  var tabs=box.querySelector(".tabs"),body=box.querySelector(".view");
  function fmt(r,x){var s=r.text||(x.dp==null?String(r.value):r.value.toFixed(x.dp));return (x.fmt||"{}").replace("{}",s);}
  function show(i){
    var x=views[i];
    tabs.querySelectorAll(".tab").forEach(function(t,j){t.setAttribute("aria-selected",j===i?"true":"false");});
    var top=Math.max.apply(null,x.rows.map(function(r){return r.value;}));
    var ref=x.rows.filter(function(r){return r.kind==="compare";})[0];
    var h='<p class="view-title">'+x.title+'</p><p class="view-unit">'+x.unit+' · '+(x.higher?"higher is better":"lower is better")+'</p><div class="rows">';
    x.rows.forEach(function(r,k){
      h+='<div class="row '+(r.kind||"other")+'" tabindex="0" data-k="'+k+'"><span class="lab">'+r.label+'</span><span class="track"><span class="fill" data-w="'+(100*r.value/top)+'"></span><span class="val">'+fmt(r,x)+'</span></span></div>';
    });
    h+='</div><p class="say" aria-live="polite"></p>'+(x.note?'<p class="view-note">'+x.note+'</p>':'');
    body.innerHTML=h;
    var say=body.querySelector(".say");
    function tell(k){
      var r=x.rows[k];
      if(r.say){say.textContent=r.say;return;}
      if(!ref||r===ref){say.textContent=r.label+": "+fmt(r,x)+".";return;}
      var diff=r.value-ref.value, word=diff<0?"lower":"higher", pct=(x.fmt||"").indexOf("%")>=0, how;
      if(pct){how=Math.abs(diff).toFixed(x.dp==null?1:x.dp)+" points "+word;}
      else if(x.higher){how=Math.abs(diff).toFixed(x.dp==null?2:x.dp)+" "+word;}
      else{how=Math.abs(100*diff/ref.value).toFixed(0)+" % "+word;}
      say.textContent=r.label+": "+fmt(r,x)+", "+how+" than "+ref.label.charAt(0).toLowerCase()+ref.label.slice(1)+" ("+fmt(ref,x)+").";
    }
    var o=x.rows.map(function(r){return r.kind;}).lastIndexOf("ours"); if(x.say){say.textContent=x.say;}else{tell(o<0?0:o);}
    body.querySelectorAll(".row").forEach(function(el){
      var f=function(){tell(+el.dataset.k);}; el.addEventListener("mouseenter",f); el.addEventListener("focus",f); el.addEventListener("click",f);
    });
    requestAnimationFrame(function(){requestAnimationFrame(function(){
      body.querySelectorAll(".fill").forEach(function(f){f.style.width="calc("+f.dataset.w+"% - "+(0.84*f.dataset.w)+"px)";});
    });});
  }
  views.forEach(function(x,i){
    var t=document.createElement("button"); t.type="button"; t.className="tab"; t.setAttribute("role","tab"); t.textContent=x.tab;
    t.addEventListener("click",function(){show(i);}); tabs.appendChild(t);
  });
  show(0);
});
</script>
"""

JS2 = r"""
<script>
(function(){
var C={ours:"#0C7383",compare:"#8A9AA0",other:"#5FA3AC",alt:"#9C6414",ink:"#13252E",muted:"#4F646D",line:"#D2DEE1"};
function el(t,a,h){var s="<"+t;for(var k in a){s+=" "+k+'="'+a[k]+'"';}return s+">"+(h==null?"":h)+"</"+t+">";}
function num(v,dp){return dp==null?String(v):v.toFixed(dp);}
function bars(r,box,say){
  var top=Math.max.apply(null,r.rows.map(function(x){return x.value;})),h='<div class="rows">';
  r.rows.forEach(function(x,k){h+='<div class="row '+(x.kind||"other")+'" tabindex="0" data-k="'+k+'"><span class="lab">'+x.label+'</span><span class="track"><span class="fill" data-w="'+(100*x.value/top)+'"></span><span class="val">'+(x.text||num(x.value,r.dp))+(r.suffix||"")+'</span></span></div>';});
  box.innerHTML=h+"</div>";
  box.querySelectorAll(".row").forEach(function(e){var f=function(){var x=r.rows[+e.dataset.k];say(x.say||(x.label+": "+(x.text||num(x.value,r.dp))+(r.suffix||"")+"."));};e.addEventListener("mouseenter",f);e.addEventListener("focus",f);e.addEventListener("click",f);});
  requestAnimationFrame(function(){requestAnimationFrame(function(){box.querySelectorAll(".fill").forEach(function(f){f.style.width="calc("+f.dataset.w+"% - "+(0.84*f.dataset.w)+"px)";});});});
}
function axis(W,H,m,y0,y1,ticks,dp,suffix){
  var s="";ticks.forEach(function(t){var y=m.t+(H-m.t-m.b)*(1-(t-y0)/(y1-y0));
    s+=el("line",{x1:m.l,x2:W-m.r,y1:y,y2:y,stroke:t===0?C.muted:C.line,"stroke-width":1});
    s+=el("text",{x:m.l-8,y:y+4,"text-anchor":"end","font-size":13,fill:C.muted},num(t,dp)+(suffix||""));});return s;}
function lines(r,box,say){
  var W=760,H=270,m={l:48,r:150,t:14,b:44},n=r.x.length,y0=r.min||0,y1=r.max;
  var X=function(i){return m.l+(W-m.l-m.r)*(n===1?0.5:i/(n-1));},Y=function(v){return m.t+(H-m.t-m.b)*(1-(v-y0)/(y1-y0));};
  var s=axis(W,H,m,y0,y1,r.ticks,r.tdp,r.suffix);
  r.x.forEach(function(t,i){s+=el("text",{x:X(i),y:H-m.b+20,"text-anchor":"middle","font-size":13.5,fill:C.muted},t);});
  s+=el("text",{x:(m.l+W-m.r)/2,y:H-4,"text-anchor":"middle","font-size":13.5,fill:C.muted},r.xlabel);
  r.series.forEach(function(q,j){var col=C[q.kind]||C.other,d="",last=null;
    q.values.forEach(function(v,i){if(v==null)return;d+=(d?"L":"M")+X(i)+" "+Y(v);last=[X(i),Y(v)];});
    var len=2000;s+=el("path",{d:d,fill:"none",stroke:col,"stroke-width":q.kind==="ours"?3:2,"stroke-linejoin":"round","stroke-dasharray":len,"stroke-dashoffset":len,style:"transition:stroke-dashoffset 1.2s ease-out "+(0.15*j)+"s","class":"ln"});
    q.values.forEach(function(v,i){if(v==null)return;s+=el("circle",{cx:X(i),cy:Y(v),r:5,fill:"#fff",stroke:col,"stroke-width":2,"class":"pt"});
      s+=el("circle",{cx:X(i),cy:Y(v),r:14,fill:"transparent","class":"hit",tabindex:0,"data-s":j,"data-i":i});});
    s+=el("text",{x:last[0]+10,y:last[1]+(q.dy||0)+4,"font-size":14,"font-weight":q.kind==="ours"?700:500,fill:C.ink},q.name);});
  box.innerHTML=el("svg",{"class":"chart",viewBox:"0 0 "+W+" "+H,role:"img","aria-label":r.title},s);
  requestAnimationFrame(function(){requestAnimationFrame(function(){box.querySelectorAll(".ln").forEach(function(p){p.style.strokeDashoffset=0;});});});
  box.querySelectorAll(".hit").forEach(function(e){var f=function(){var q=r.series[+e.dataset.s],i=+e.dataset.i,t=r.x[i]+" "+r.xunit+" · ";
    t+=r.series.filter(function(z){return z.values[i]!=null;}).map(function(z){return z.name+" "+num(z.values[i],r.dp)+(r.suffix||"");}).join(", ")+".";say(t);};
    e.addEventListener("mouseenter",f);e.addEventListener("focus",f);e.addEventListener("click",f);});
}
function dots(r,box,say){
  var W=760,rowH=58,m={l:150,r:30,t:34,b:16},H=m.t+m.b+rowH*r.rows.length,x0=r.min,x1=r.max;
  var X=function(v){return m.l+(W-m.l-m.r)*(v-x0)/(x1-x0);},s="";
  r.ticks.forEach(function(t){s+=el("line",{x1:X(t),x2:X(t),y1:m.t-6,y2:H-m.b,stroke:t===0?C.muted:C.line,"stroke-width":1});
    s+=el("text",{x:X(t),y:m.t-12,"text-anchor":"middle","font-size":13,fill:C.muted},(t>0&&!r.plain?"+":"")+t+(r.suffix||""));});
  r.rows.forEach(function(row,k){var y=m.t+rowH*(k+0.5);
    s+=el("text",{x:m.l-16,y:y+5,"text-anchor":"end","font-size":15,"font-weight":600,fill:C.ink},row.label);
    var vs=row.marks.map(function(q){return q.value;});s+=el("line",{x1:X(Math.min.apply(null,vs)),x2:X(Math.max.apply(null,vs)),y1:y,y2:y,stroke:C.line,"stroke-width":2});
    row.marks.forEach(function(q,j){var col=C[q.kind]||C.other,meas=q.kind==="ink";
      s+=meas?el("rect",{x:X(q.value)-2,y:y-17,width:4,height:34,fill:C.ink,"class":"pt"}):el("circle",{cx:X(q.value),cy:y,r:q.kind==="ours"?9:7,fill:col,stroke:"#fff","stroke-width":2,"class":"pt"});
      s+=el("circle",{cx:X(q.value),cy:y,r:15,fill:"transparent","class":"hit",tabindex:0,"data-k":k,"data-j":j});});});
  box.innerHTML=el("svg",{"class":"chart",viewBox:"0 0 "+W+" "+H,role:"img","aria-label":r.title},s)+'<div class="keys">'+r.keys.map(function(q){return '<span><i class="o" style="background:'+(q.kind==="ink"?C.ink:C[q.kind])+(q.kind==="ink"?";border-radius:1px;width:4px;height:14px;vertical-align:-3px":"")+'"></i>'+q.name+'</span>';}).join("")+"</div>";
  box.querySelectorAll(".hit").forEach(function(e){var f=function(){var row=r.rows[+e.dataset.k],q=row.marks[+e.dataset.j],me=row.marks[0];
    if(r.plain){say(row.say||(row.label+": "+row.marks.map(function(z){return z.name+" "+num(z.value,r.dp)+(r.suffix||"");}).join(", ")+"."));return;}
    say(row.label+" · "+q.name+": "+(q.value>0?"+":"")+num(q.value,r.dp)+(q===me?" (what the unit measured).":", "+num(Math.abs(q.value-me.value),r.dp)+" away from the measured "+(me.value>0?"+":"")+num(me.value,r.dp)+"."));};
    e.addEventListener("mouseenter",f);e.addEventListener("focus",f);e.addEventListener("click",f);});
}
function scatter(d,box,say){
  var W=520,H=300,m={l:44,r:14,t:10,b:42},X=function(v){return m.l+(W-m.l-m.r)*(v-d.x[0])/(d.x[1]-d.x[0]);},Y=function(v){return m.t+(H-m.t-m.b)*(1-(v-d.y[0])/(d.y[1]-d.y[0]));},s="";
  d.yt.forEach(function(t){s+=el("line",{x1:m.l,x2:W-m.r,y1:Y(t),y2:Y(t),stroke:C.line});s+=el("text",{x:m.l-7,y:Y(t)+4,"text-anchor":"end","font-size":12.5,fill:C.muted},t);});
  d.xt.forEach(function(t){s+=el("text",{x:X(t),y:H-m.b+18,"text-anchor":"middle","font-size":12.5,fill:C.muted},t);});
  s+=el("text",{x:(m.l+W-m.r)/2,y:H-4,"text-anchor":"middle","font-size":13,fill:C.muted},d.xlabel);
  s+=el("text",{x:12,y:m.t+6,"font-size":13,fill:C.muted,transform:"rotate(-90 12 "+(m.t+6)+")","text-anchor":"end"},d.ylabel);
  d.pts.forEach(function(p,i){s+=el("circle",{cx:X(p[0]),cy:Y(p[1]),r:4.2,fill:C.compare,"fill-opacity":.55,stroke:"#fff","stroke-width":1,"class":"pt hit",tabindex:-1,"data-g":p[2],"data-i":i});});
  box.innerHTML=el("svg",{"class":"chart",viewBox:"0 0 "+W+" "+H,role:"img","aria-label":d.label},s);
  var all=box.querySelectorAll("circle.pt");
  function light(g,i){var n=0;all.forEach(function(c){var on=c.dataset.g==g;if(on)n++;c.setAttribute("fill",on?C.ours:C.compare);c.setAttribute("fill-opacity",on?1:.3);c.setAttribute("r",on?5.5:4.2);});
    var p=d.pts[i];say("Catalyst "+g+": "+n+" runs. This run: catalyst-to-oil "+p[0].toFixed(1)+", conversion "+p[1].toFixed(1)+" wt%.");}
  all.forEach(function(c){var f=function(){light(c.dataset.g,+c.dataset.i);};c.addEventListener("mouseenter",f);c.addEventListener("click",f);});
  light(d.first,d.pts.map(function(p){return p[2];}).indexOf(d.first));
}
document.querySelectorAll(".qx").forEach(function(box){
  var V=JSON.parse(box.querySelector("script[type='application/json']").textContent),tabs=box.querySelector(".tabs"),body=box.querySelector(".qbody"),timer=[];
  function show(i){var v=V[i];timer.forEach(clearTimeout);timer=[];
    tabs.querySelectorAll(".tab").forEach(function(t,j){t.setAttribute("aria-selected",j===i?"true":"false");});
    var d=v.data,h='<div class="qhead"><div class="qbadge">'+v.badge+'</div><div><p class="qtext">'+v.q+'</p><p class="qwhy">'+v.why+'</p></div></div><div class="steps">';
    h+='<div class="step"><h4><b>1</b>The data</h4><p class="src">'+d.source+'</p><p class="srcnote">'+d.note+'</p>';
    if(d.scatter){h+='<div class="dviz" style="margin-top:12px"></div><p class="say dsay" style="margin-top:8px;font-size:14.5px;min-height:0"></p>';}
    if(d.matrix){h+='<div class="matrix">'+d.matrix.map(function(g){return new Array(g.n+1).join('<i'+(g.on?' class="on"':'')+'></i>');}).join("")+'</div><div class="mkey">'+d.matrix.map(function(g){return '<span><i style="background:'+(g.on?C.ours:"#B9C6CB")+'"></i>'+g.n+" "+g.label+'</span>';}).join("")+"</div>";}
    h+='<div class="chips">'+d.chips.map(function(c){return '<span class="chip2"><b>'+c[0]+'</b>'+c[1]+'</span>';}).join("")+'</div></div>';
    h+='<div class="step"><h4><b>2</b>The model</h4><div class="flow">'+v.model.map(function(k,j){return (j?'<div class="arrow"><svg viewBox="0 0 14 20"><path d="M7 0 V15 M2 10 L7 16 L12 10" fill="none" stroke="currentColor" stroke-width="1.8"/></svg></div>':'')+'<div class="blk '+k.kind+'"><span class="kind">'+({data:"data",physics:"physics",ai:"AI",opt:"optimiser",out:"answer"})[k.kind]+'</span><b>'+k.title+'</b>'+k.text+'</div>';}).join("")+'</div></div>';
    var r=v.result;h+='<div class="step wide"><h4><b>3</b>The result</h4><p class="rtitle">'+r.title+'</p><p class="runit">'+r.unit+'</p><div class="rviz"></div><p class="say" aria-live="polite"></p>'+(r.note?'<p class="view-note">'+r.note+'</p>':'')+'</div>';
    if(v.test){h+='<div class="step"><h4><b>4</b>How it was tested</h4><p class="tst">'+v.test+'</p></div><div class="step"><h4><b>5</b>What it means, and its limit</h4><p class="tst">'+v.means+'</p><p class="tst lim">'+v.limit+'</p></div>';}
    h+='</div>';
    body.innerHTML=h;
    body.querySelectorAll(".blk").forEach(function(e,j){timer.push(setTimeout(function(){e.classList.add("in");},120+220*j));});
    var sayEl=body.querySelector(".step.wide .say"),say=function(t){sayEl.textContent=t;};say(r.say);
    ({bars:bars,lines:lines,dots:dots})[r.type](r,body.querySelector(".rviz"),say);
    if(d.scatter){var ds=body.querySelector(".dsay");scatter(d.scatter,body.querySelector(".dviz"),function(t){ds.textContent=t;});}
  }
  V.forEach(function(v,i){var t=document.createElement("button");t.type="button";t.className="tab";t.setAttribute("role","tab");t.innerHTML=v.tab+"<small>"+v.tabsub+"</small>";t.addEventListener("click",function(){show(i);});tabs.appendChild(t);});
  show(0);
});
})();
</script>
"""

def questions(x):
    if not x: return ""
    data = json.dumps(x["views"], ensure_ascii=False).replace("</", "<\\/")
    return ('<section id="work" aria-labelledby="work-h"><h2 id="work-h">%s</h2><p class="intro">%s</p>'
            '<div class="qx"><div class="tabs" role="tablist"></div><div class="qbody"></div><script type="application/json">%s</script></div></section>'
            % (e(x["title"]), rich(x["intro"]), data))

def explorer(x):
    if not x: return ""
    data = json.dumps(x["views"], ensure_ascii=False).replace("</", "<\\/")
    return ('<div class="explorer"><h3>%s</h3><p class="hint">%s</p><div class="tabs" role="tablist"></div><div class="view"></div>'
            '<div class="legend"><span><i style="background:#0C7383"></i>our answer</span><span><i style="background:#B9C6CB"></i>the simple thing it is compared with</span><span><i style="background:#8FB9C0"></i>other methods</span></div>'
            '<script type="application/json">%s</script></div>' % (e(x["title"]), e(x["hint"]), data))

def extra(p, kind):
    f = HERE / "extra" / (p["slug"] + kind)
    return f.read_text() if f.exists() else ""

def page(p):
    url = BASE + p["slug"] + "/"
    acts = "".join('<a class="btn%s" href="%s">%s</a>' % (" primary" if i == 0 else "", e(a["href"]), e(a["label"]))
                   for i, a in enumerate(p["actions"]))
    res = ""
    for g in p["results"]["groups"]:
        if g.get("label"): res += '<p class="group">%s</p>' % e(g["label"])
        res += '<div class="cards">%s</div>' % "".join(card(c) for c in g["cards"])
    cols = "".join('<div class="col"><h3>%s</h3><ul>%s</ul></div>'
                   % (e(c["title"]), "".join("<li>%s</li>" % rich(x) for x in c["items"])) for c in p.get("built", []))
    built = ('<section id="built" aria-labelledby="built-h"><h2 id="built-h">How it was built</h2><div class="cols">%s</div></section>' % cols) if p.get("built") else ""
    art = (HERE / "art" / (p["slug"] + ".svg")).read_text()
    c = p.get("cover")
    cover = ('<div><a class="cover" href="%s"><img src="og.png" width="1200" height="627" alt="%s"></a><p class="cap">%s</p></div>'
             % (e(c["href"]), e(c["alt"]), e(c["caption"]))) if c else ""
    question = ('<section id="question" aria-labelledby="question-h"><h2 id="question-h">The question</h2><div class="split"><div>%s</div>%s</div></section>'
                % ("".join('<p class="intro">%s</p>' % rich(x) for x in p["question"]), cover)) if p.get("question") else ""
    nav = "".join('<a href="#%s">%s</a>' % kv for kv in [("results", "Results")] + [tuple(x) for x in p.get("nav", [["question", "The question"]])] + ([("work", p["questions"]["nav"])] if p.get("questions") else [("built", "How it was built")]) + [("limits", "Limits"), ("links", "Links")])
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(p["title"])} · chemai</title>
<meta name="description" content="{e(p["description"])}">
<meta property="og:title" content="{e(p["title"])}">
<meta property="og:description" content="{e(p["description"])}">
<meta property="og:type" content="website">
<meta property="og:url" content="{url}">
<meta property="og:image" content="{url}og.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="627">
<meta name="twitter:card" content="summary_large_image">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,100..900&display=swap" rel="stylesheet">
<style>{CSS}{extra(p, ".css")}</style>
{extra(p, ".head.html")}
</head>
<body>
<div class="wrap">
<header class="bar">
  <a class="brand" href="../"><span class="mark">MT</span><span>Engineering in Motion</span></a>
  <nav aria-label="Page">{nav}</nav>
</header>
<main>
<div class="hero">
  <div>
    <p class="num">Project {p["number"]}</p>
    <h1>{e(p["title"])}</h1>
    <p class="lede">{rich(p["lede"])}</p>
    <div class="actions">{acts}</div>
  </div>
  {art}
</div>
<section id="results" aria-labelledby="results-h">
  <h2 id="results-h">Results</h2>
  <p class="intro">{rich(p["results"]["intro"])}</p>
  {res}
  {explorer(p.get("explorer"))}
</section>
{extra(p, ".html")}
{question}
{questions(p.get("questions"))}
{built}
<section id="limits" aria-labelledby="limits-h">
  <h2 id="limits-h">Limits</h2>
  <ul class="limits">{"".join("<li>%s</li>" % rich(x) for x in p["limits"])}</ul>
</section>
<section id="links" aria-labelledby="links-h">
  <h2 id="links-h">Links</h2>
  <div class="links">{"".join(link(l) for l in p["links"])}</div>
</section>
</main>
<footer>
  <p>{rich(p["footer"])}</p>
  <p>Implementation assisted by AI tools; the engineering framing, interpretation and validation are the author's.</p>
</footer>
</div>
{JS}{JS2}{extra(p, ".js.html")}
</body>
</html>
"""
