"""One template for every project page.

    python site/build_console.py            # writes <slug>/index.html for each file in site/content
    python site/build_console.py OUT_DIR    # writes into OUT_DIR instead (preview)

Each project is one JSON file in site/content. Every page has the same seven steps:
the problem, try it, the data, the questions (data, model, result, test, limit),
what a plant should record, the limits, the code.
"""
import json, pathlib, sys
import build_pages as bp
e, rich = bp.e, bp.rich
HERE = pathlib.Path(__file__).resolve().parent

CSS = r"""
:root{--bg:#FFFFFF;--panel:#FFFFFF;--panel2:#F5F9F9;--line:#DCE5E7;--ink:#13252E;--muted:#55696F;--teal:#0C7383;--teal-soft:#E6F2F3;
--amber:#9C6414;--amberf:#D29A3A;--red:#A3402F;--green:#2C7A55;--bar:#B9C6CB;--paper:#F6F9F9;--white:#FFFFFF;
--f:"Archivo",system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif;--mono:ui-monospace,"SF Mono",Menlo,Consolas,monospace}
*{box-sizing:border-box;margin:0;padding:0}html{scroll-behavior:smooth}
body{background:var(--bg);color:var(--ink);font:400 18px/1.65 var(--f);font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased}
a{color:var(--teal)}:focus-visible{outline:2px solid var(--teal);outline-offset:3px;border-radius:4px}
.wrap{width:min(1180px,100% - 32px);margin:0 auto}
.top{font-size:12px;position:sticky;top:0;z-index:20;background:rgba(255,255,255,.94);backdrop-filter:blur(6px);display:flex;flex-wrap:wrap;align-items:center;gap:8px 18px;padding:12px 0;border-bottom:1px solid var(--line);font:600 13px var(--mono);letter-spacing:.06em;text-transform:uppercase}
.top a{color:var(--ink);text-decoration:none}.top a.step{color:var(--muted);padding:4px 10px;border-radius:999px;border:1px solid transparent}.top a.step b{color:var(--teal);margin-right:6px}.top a.step.on{color:var(--ink);border-color:var(--teal);background:var(--teal-soft)}.top .sp{flex:1}
.pulse{display:inline-block;width:9px;height:9px;border-radius:50%;background:var(--green);margin-right:8px;animation:blink 2.4s infinite}
@keyframes blink{50%{opacity:.35}}
.tagc{border:1px solid var(--line);border-radius:4px;padding:3px 8px;color:var(--muted)}
.hero{display:grid;grid-template-columns:minmax(0,.95fr) minmax(0,1.05fr);gap:40px;align-items:center;padding:44px 0 36px}
.kicker{font:600 13px var(--mono);letter-spacing:.12em;color:var(--teal);text-transform:uppercase;margin-bottom:14px}
h1{font-weight:720;font-stretch:118%;font-size:clamp(40px,5.6vw,68px);line-height:.98;letter-spacing:-.02em;margin-bottom:20px}
h1 em{font-style:normal;color:var(--teal)}h1{font-size:clamp(36px,4.6vw,56px)!important;line-height:1.04!important}
.lede{font-size:20px;color:var(--muted);max-width:32em}.lede b{color:var(--ink);font-weight:600}
.actions{display:flex;flex-wrap:wrap;gap:12px;margin-top:26px}
.btn{font:600 15px var(--f);padding:12px 18px;border-radius:6px;text-decoration:none;border:1.5px solid var(--line);color:var(--ink);background:transparent;cursor:pointer}
.btn.primary{background:var(--ink);border-color:var(--ink);color:#fff}.btn.primary:hover{background:var(--teal);border-color:var(--teal)}.btn:hover{border-color:var(--teal)}
.mimic{background:var(--panel2);border:1px solid var(--line);border-radius:12px;padding:14px 14px 8px;position:relative}
.mimic .cap{position:absolute;left:16px;top:12px;font:600 12px var(--mono);letter-spacing:.08em;color:var(--muted);text-transform:uppercase}
.pid{width:100%;height:auto;display:block}.pid text{font-family:var(--f)}
.link-dots circle{fill:var(--panel);stroke:var(--teal);stroke-width:1.6}
.flowline{stroke-dasharray:10 8;animation:flow 1.2s linear infinite}@keyframes flow{to{stroke-dashoffset:-18}}
.pel{transition:fill 1.2s}
.live{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin-top:6px}
.read{background:var(--white);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.read span{display:block;font:600 11.5px var(--mono);letter-spacing:.06em;color:var(--muted);text-transform:uppercase}
.read b{font:500 26px var(--mono);letter-spacing:-.02em}.read.t b{color:var(--ink)}.read.o b{color:var(--amber)}.read.a b{color:var(--teal)}
.trend{width:100%;height:92px;display:block;margin-top:8px;background:var(--white);border:1px solid var(--line);border-radius:8px}
.illus{font-size:12.5px;color:var(--muted);margin-top:6px}
section{padding:64px 0;border-top:1px solid var(--line);scroll-margin-top:60px}
.sh{display:flex;align-items:baseline;gap:14px;margin-bottom:6px}
.sh span{flex:0 0 auto;width:40px;height:40px;border-radius:50%;background:var(--ink);color:#fff;display:grid;place-items:center;font:700 16px var(--f);align-self:center}
h2{font-weight:680;font-stretch:114%;font-size:clamp(28px,3.4vw,40px);line-height:1.08;letter-spacing:-.01em}
.intro{color:var(--muted);max-width:42em;margin:10px 0 28px}.intro b{color:var(--ink);font-weight:600}
.facts{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border:1px solid var(--line);border-radius:12px;margin:0 0 56px;background:#fff}
.facts div{padding:20px 22px}.facts div+div{border-left:1px solid var(--line)}.facts b{display:block;font-weight:340;font-stretch:116%;font-size:38px;line-height:1.05;letter-spacing:-.02em}.facts span{display:block;color:var(--muted);font-size:15.5px;line-height:1.4;margin-top:6px}
.story{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px;counter-reset:s}
.sc{border:1px solid var(--line);border-radius:12px;padding:20px;background:#fff}.sc svg{width:100%;height:auto;display:block;background:var(--panel2);border-radius:8px;margin-bottom:14px}
.sc h3{font-weight:650;font-stretch:108%;font-size:20px;line-height:1.25;margin-bottom:6px}.sc h3::before{counter-increment:s;content:counter(s) " · ";color:var(--teal)}.sc p{font-size:16.5px;color:var(--muted)}.sc p b{color:var(--ink)}
.grow{stroke-dasharray:1;stroke-dashoffset:1}.seen .grow{animation:grow 1.6s ease-out forwards}@keyframes grow{to{stroke-dashoffset:0}}
.spin{animation:spin 1.6s linear infinite}@keyframes spin{to{transform:rotate(360deg)}}
.units{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:18px;margin-bottom:22px}
.unit{border:1px solid var(--line);border-radius:12px;padding:22px;display:grid;grid-template-columns:1fr;gap:16px;background:#fff;align-content:start}.unit svg{width:100%;height:230px;background:var(--panel2);border-radius:8px}.unit h3{font-weight:660;font-stretch:108%;font-size:22px;margin-bottom:6px}.unit p{font-size:16px;color:var(--muted)}.unit ul{margin:10px 0 0 18px;font-size:15.5px}
.filter{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:14px}.fbtn{font:600 14.5px var(--f);padding:8px 14px;border-radius:999px;border:1.5px solid var(--line);background:#fff;color:var(--ink);cursor:pointer}.fbtn[aria-pressed="true"]{background:var(--ink);border-color:var(--ink);color:#fff}
.sources{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
.so{border:1px solid var(--line);border-radius:12px;padding:18px;background:#fff;transition:opacity .3s,transform .3s}.so.dim{opacity:.22;transform:scale(.98)}
.so .for{font:700 12px var(--mono);letter-spacing:.06em;color:var(--teal);text-transform:uppercase}.so h3{font-size:17.5px;font-weight:650;line-height:1.3;margin:6px 0 4px}.so .ref{font-size:14px;color:var(--muted)}
.so .big{font-weight:340;font-stretch:116%;font-size:34px;line-height:1.1;margin-top:12px}.so .unitl{font-size:14.5px;color:var(--muted)}
.so .lic{display:inline-block;margin-top:12px;font:600 12px var(--mono);padding:3px 8px;border-radius:4px;background:var(--paper);border:1px solid var(--line)}.so .lic.no{border-color:var(--amberf);color:var(--amber)}
.tst{font-size:16px;color:var(--muted)}.tst+.tst{margin-top:10px}.tst.lim{color:var(--amber)}
.plant{display:grid;gap:10px}.pr{display:grid;grid-template-columns:44px minmax(0,1fr) minmax(0,.7fr);gap:16px;align-items:center;border:1px solid var(--line);border-radius:10px;padding:14px 18px;background:#fff;cursor:pointer}
.pr .box{width:28px;height:28px;border-radius:6px;border:2px solid var(--ink);display:grid;place-items:center;font-weight:800;color:#fff}.pr.on .box{background:var(--teal);border-color:var(--teal)}.pr b{font-weight:650}.pr span{color:var(--muted);font-size:15.5px}
.pr .gets{font-size:15px;color:var(--muted);opacity:.35;transition:opacity .3s}.pr.on .gets{opacity:1;color:var(--teal);font-weight:600}
.code{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}.cd{border:1px solid var(--line);border-radius:12px;padding:18px;background:#fff;text-decoration:none;color:var(--ink);display:block}.cd:hover{border-color:var(--teal)}
.cd code{font:600 13.5px var(--mono);color:var(--teal)}.cd h3{font-size:17.5px;font-weight:650;margin:6px 0 4px}.cd p{font-size:15px;color:var(--muted)}
.here{font-size:15px;color:var(--teal);font-weight:600;margin-top:10px}
/* seat */
.seat{background:var(--panel2);border:1px solid var(--line);border-radius:14px;padding:28px}
.round{font:600 13px var(--mono);letter-spacing:.08em;color:var(--amber);text-transform:uppercase}
.brief{font-size:22px;line-height:1.4;font-weight:500;margin:8px 0 6px;max-width:34em}.brief b{color:var(--amber);font-weight:700}
.ask{color:var(--muted);margin-bottom:20px}
.scale{position:relative;height:120px;margin:26px 8px 8px;user-select:none;touch-action:none}
.scale .rail{position:absolute;left:0;right:0;top:58px;height:4px;background:var(--line);border-radius:2px}
.scale .tick{position:absolute;top:50px;width:1px;height:20px;background:var(--line)}
.scale .tl{position:absolute;top:78px;transform:translateX(-50%);font:500 13px var(--mono);color:var(--muted)}
.mk{position:absolute;top:60px;transform:translate(-50%,-50%);display:grid;justify-items:center;pointer-events:none;transition:left .9s cubic-bezier(.2,.8,.2,1),opacity .4s}
.mk i{width:18px;height:18px;border-radius:50%;border:3px solid var(--panel2);display:block}
.mk em{position:absolute;bottom:20px;white-space:nowrap;font:600 12.5px var(--mono);font-style:normal;padding:3px 7px;border-radius:4px;background:#fff;border:1px solid currentColor}
.mk.you{color:var(--ink);pointer-events:auto;cursor:grab;transition:none}.mk.you i{background:var(--ink);width:24px;height:24px}
.mk.lab{color:var(--amber)}.mk.lab i{background:var(--amberf)}.mk.ai{color:var(--teal)}.mk.ai i{background:var(--teal)}.mk.ai em{bottom:auto;top:20px}
.mk.real{color:var(--green)}.mk.real i{background:var(--green);border-radius:2px;width:6px;height:34px;border:0}.mk.real em{bottom:28px}
.mk.hide{opacity:0}
.opts{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px;margin:18px 0 6px}
.opt{border:2px solid var(--line);border-radius:12px;padding:16px;background:#fff;text-align:left;font:inherit;color:var(--ink);display:grid;gap:10px}
.opt .nm{font:700 13px var(--mono);letter-spacing:.06em;color:var(--teal)}.opt svg{width:100%;height:110px;background:var(--panel2);border-radius:8px}.opt audio{width:100%}
.opt .choose{justify-self:start}.opt.right{border-color:var(--green);background:#F1F8F4}.opt.wrong{border-color:var(--amberf)}.opt .rev{font-size:15px;color:var(--muted);min-height:1.4em}.opt.right .rev{color:var(--green);font-weight:600}.opt.wrong .rev{color:var(--amber);font-weight:600}
.tally{display:grid;gap:8px;margin-top:12px}.tally div{display:grid;grid-template-columns:minmax(0,1fr) auto auto;gap:14px;background:#fff;border:1px solid var(--line);border-radius:8px;padding:10px 14px;font-size:15.5px}.tally b{font:600 15px var(--mono)}.tally .ans{color:var(--teal)}
.seatrow{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-top:8px}
.verdict{margin-top:16px;padding:14px 16px;border-radius:8px;background:#fff;border:1px solid var(--line);min-height:3.4em}
.score{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-top:16px}
.score div{background:#fff;border:1px solid var(--line);border-radius:8px;padding:12px}
.score span{display:block;font:600 11.5px var(--mono);letter-spacing:.06em;color:var(--muted);text-transform:uppercase}
.score b{font:500 28px var(--mono)}.score .y b{color:var(--ink)}.score .a b{color:var(--teal)}.score .l b{color:var(--amber)}
/* faceplates */
.plates{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}
.plate{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 12px 12px;text-align:left;color:var(--ink);cursor:pointer;font:inherit;display:grid;gap:8px;position:relative;transition:transform .15s,border-color .15s}
.plate:hover{transform:translateY(-3px);border-color:var(--teal)}
.plate[aria-selected="true"]{border-color:var(--teal);box-shadow:0 0 0 1px var(--teal),0 8px 22px rgba(12,115,131,.14)}
.plate .tag{font:700 12.5px var(--mono);letter-spacing:.08em;color:var(--teal)}
.plate .nm{font-size:14.5px;line-height:1.3;font-weight:600;min-height:3.9em}
.cols2{display:grid;grid-template-columns:1fr 1fr;gap:8px;height:96px;align-items:end;border-bottom:1px solid var(--line)}
.cols2 i{display:block;border-radius:4px 4px 0 0;height:0;transition:height 1.1s cubic-bezier(.2,.8,.2,1)}
.cols2 .c{background:var(--bar)}.cols2 .o{background:var(--teal)}
.pv{display:grid;grid-template-columns:1fr 1fr;gap:8px;font:500 15px var(--mono)}.pv span{display:block;font:600 10.5px var(--mono);color:var(--muted);letter-spacing:.05em;text-transform:uppercase}
.pv .o{color:var(--teal)}
.gain{font:700 12px var(--mono);color:var(--green);letter-spacing:.04em}
/* detail panel (re-skin of the shared question panel) */
.qx{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:26px;margin-top:14px}
.qx .tabs{display:none}
.qhead{display:grid;grid-template-columns:auto minmax(0,1fr);gap:18px;align-items:start;margin-bottom:24px}
.qbadge{width:54px;height:54px;border-radius:8px;background:#fff;border:1.5px solid var(--teal);color:var(--teal);display:grid;place-items:center;font:700 15px var(--mono)}
.qtext{font-weight:660;font-stretch:110%;font-size:clamp(23px,2.5vw,30px);line-height:1.15}.qwhy{color:var(--muted);margin-top:8px;max-width:46em}
.steps{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.15fr);gap:16px}
.step{border:1px solid var(--line);border-radius:10px;padding:18px;background:var(--paper);min-width:0}.step.wide{grid-column:1 / -1}
.step h4{font:600 12.5px var(--mono);letter-spacing:.1em;text-transform:uppercase;color:var(--muted);margin-bottom:12px;display:flex;align-items:center;gap:10px}
.step h4 b{width:22px;height:22px;border-radius:4px;background:var(--teal);color:#fff;display:grid;place-items:center;font-size:12px}
.src{font-weight:600;font-size:17px;line-height:1.35}.srcnote{font-size:14.5px;color:var(--muted);margin-top:4px}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}.chip2{background:#fff;border:1px solid var(--line);border-radius:6px;padding:6px 10px;font-size:14px}.chip2 b{font-family:var(--mono);margin-right:6px;color:var(--teal)}
.matrix{display:flex;flex-wrap:wrap;gap:3px;margin-top:16px}.matrix i{width:9px;height:9px;border-radius:50%;background:var(--bar)}.matrix i.on{background:var(--teal)}
.mkey{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:13.5px;color:var(--muted);margin-top:10px}.mkey i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}
.blk{border-radius:8px;padding:11px 14px;border:1.5px solid var(--line);background:var(--panel);font-size:15px;line-height:1.4;opacity:0;transform:translateY(6px);transition:opacity .45s,transform .45s;color:var(--muted)}
.blk.in{opacity:1;transform:none}.blk b{display:block;font-weight:650;font-size:16px;color:var(--ink)}
.blk .kind{float:right;font:700 11px var(--mono);letter-spacing:.06em;text-transform:uppercase;padding:2px 7px;border-radius:4px;margin-left:8px}
.blk.data{border-style:dashed}.blk.data .kind{background:var(--line);color:var(--ink)}
.blk.physics{border-color:var(--ink)}.blk.physics .kind{background:var(--ink);color:#fff}
.blk.ai{border-color:var(--teal);background:var(--teal-soft)}.blk.ai .kind{background:var(--teal);color:#fff}
.blk.opt{border-color:var(--amberf);background:#FBF5EA}.blk.opt .kind{background:var(--amberf);color:#fff}
.blk.out{background:var(--ink);border-color:var(--ink);color:#C9D8DC}.blk.out b{color:#fff}.blk.out .kind{background:#fff;color:var(--ink)}
.arrow{height:20px;display:grid;place-items:center;color:var(--muted)}.arrow svg{width:14px;height:20px}
.rtitle{font-weight:650;font-stretch:108%;font-size:21px;line-height:1.25}.runit{font-size:14.5px;color:var(--muted);margin:2px 0 14px}
.chart{width:100%;height:auto;display:block;overflow:visible}.chart text{font-family:var(--f)}.chart .hit{cursor:pointer}
.rows{display:grid;gap:10px}.row{display:grid;grid-template-columns:minmax(120px,240px) minmax(0,1fr);gap:14px;align-items:center}
.row .lab{font-size:15px;color:var(--muted)}.row .track{display:flex;align-items:center;gap:10px}
.row .fill{height:18px;border-radius:0 4px 4px 0;background:var(--bar);width:0;transition:width .8s cubic-bezier(.2,.7,.2,1);max-width:calc(100% - 84px)}
.row .val{font:500 15.5px var(--mono)}.row.ours .lab{color:var(--ink);font-weight:600}.row.ours .fill{background:var(--teal)}.row.other .fill{background:#8FB9C0}
.say{margin-top:14px;padding:12px 14px;border-radius:6px;background:var(--teal-soft);border-left:3px solid var(--teal);font-size:15.5px;min-height:3em}
.view-note{margin-top:10px;font-size:14px;color:var(--muted)}
.keys{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13.5px;color:var(--muted);margin-top:12px}.keys i{display:inline-block;margin-right:6px}.keys i.o{width:10px;height:10px;border-radius:50%}
/* alarms */
.alarms{border:1px solid var(--line);border-radius:10px;overflow:hidden}
.alarm{display:grid;grid-template-columns:86px 110px minmax(0,1fr);gap:14px;padding:14px 18px;border-top:1px solid var(--line);background:#fff;align-items:baseline}
.alarm:first-child{border-top:0}.alarm .p{font:700 12px var(--mono);letter-spacing:.06em;color:var(--amber)}
.alarm .p::before{content:"";display:inline-block;width:9px;height:9px;background:var(--amberf);margin-right:8px}
.alarm .t{font:600 12.5px var(--mono);color:var(--muted)}.alarm b{font-weight:600}
.keysnav{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}
.keysnav a,.keysnav span{display:block;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px 16px;text-decoration:none;color:var(--ink);font-weight:600}
.keysnav small{display:block;font-weight:400;color:var(--muted);font-size:14px}.keysnav a:hover{border-color:var(--teal)}.keysnav .soon{color:var(--muted)}
footer{padding:30px 0 50px;color:var(--muted);font-size:14px;border-top:1px solid var(--line)}
@media (max-width:980px){.story,.units,.sources,.code{grid-template-columns:1fr}.unit{grid-template-columns:1fr}.pr{grid-template-columns:44px 1fr}.pr .gets{grid-column:2}.hero{grid-template-columns:1fr}.facts{grid-template-columns:1fr 1fr}.facts div:nth-child(3){border-left:0}.facts div:nth-child(n+3){border-top:1px solid var(--line)}.plates{grid-template-columns:repeat(2,minmax(0,1fr))}.steps{grid-template-columns:1fr}.score{grid-template-columns:1fr 1fr}.keysnav{grid-template-columns:1fr}.alarm{grid-template-columns:1fr;gap:2px}.row{grid-template-columns:1fr;gap:2px}.qhead{grid-template-columns:1fr}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
"""


ART = {
"cat": """<svg viewBox="0 0 300 170" role="img" aria-label="Molecules land on the surface of a catalyst pellet, react, and leave as product."><rect x="20" y="112" width="260" height="38" rx="8" fill="#E6F2F3" stroke="#0C7383" stroke-width="2"/><text x="150" y="136" text-anchor="middle" font-size="14" fill="#0C7383" font-weight="600">catalyst surface</text>
<g fill="#fff" stroke="#13252E" stroke-width="2"><circle cx="52" cy="40" r="10"/><circle cx="72" cy="40" r="10"/></g><path class="mv" d="M70 56 Q96 86 122 100" fill="none" stroke="#55696F" stroke-width="1.6" stroke-dasharray="4 4"/>
<g fill="#fff" stroke="#13252E" stroke-width="2"><circle cx="138" cy="100" r="10"/><circle cx="162" cy="100" r="10"/></g><path d="M150 82 v-14 M144 74 l6 -8 l6 8" fill="none" stroke="#0C7383" stroke-width="2"/>
<path class="mv" d="M180 96 Q210 80 232 52" fill="none" stroke="#55696F" stroke-width="1.6" stroke-dasharray="4 4"/><g fill="#0C7383" stroke="#13252E" stroke-width="2"><circle cx="240" cy="38" r="10"/><circle cx="258" cy="48" r="10"/></g>
<text x="62" y="20" text-anchor="middle" font-size="13" fill="#55696F">feed</text><text x="250" y="18" text-anchor="middle" font-size="13" fill="#55696F">product</text></svg>""",
"decay": """<svg viewBox="0 0 300 170" role="img" aria-label="Activity falls slowly as the catalyst works."><path d="M36 20 V140 H284" fill="none" stroke="#13252E" stroke-width="2"/><text x="40" y="16" font-size="13" fill="#55696F">activity</text><text x="284" y="158" text-anchor="end" font-size="13" fill="#55696F">time on stream</text>
<path class="grow" d="M36 34 C90 40 120 64 160 82 S240 112 284 118" fill="none" stroke="#0C7383" stroke-width="3" pathLength="1"/>
<g fill="#fff" stroke="#0C7383" stroke-width="1.6"><circle cx="70" cy="62" r="7"/><circle cx="88" cy="62" r="7"/><circle cx="106" cy="62" r="7"/></g><text x="88" y="88" text-anchor="middle" font-size="12.5" fill="#55696F">fresh</text>
<g stroke="#0C7383" stroke-width="1.6"><circle cx="212" cy="62" r="7" fill="#C9A66B"/><circle cx="230" cy="62" r="7" fill="#fff"/><circle cx="248" cy="62" r="7" fill="#C9A66B"/></g><text x="230" y="46" text-anchor="middle" font-size="12.5" fill="#55696F">sites covered or lost</text></svg>""",
"rare": """<svg viewBox="0 0 300 170" role="img" aria-label="The state is measured rarely; between two measurements the plant does not know."><path d="M20 96 H284" stroke="#DCE5E7" stroke-width="2"/><path class="grow" d="M20 60 C70 66 110 84 150 92 S240 118 284 122" fill="none" stroke="#13252E" stroke-width="2" pathLength="1"/>
<g fill="#fff" stroke="#9C6414" stroke-width="2.5"><circle cx="46" cy="64" r="8"/><circle cx="238" cy="113" r="8"/></g><path d="M56 64 H228" stroke="#D29A3A" stroke-width="2.5" stroke-dasharray="6 5"/>
<text x="46" y="44" text-anchor="middle" font-size="12.5" fill="#9C6414" font-weight="600">measured</text><text x="238" y="142" text-anchor="middle" font-size="12.5" fill="#9C6414" font-weight="600">measured</text>
<text x="142" y="54" text-anchor="middle" font-size="13" fill="#9C6414">the old number is kept</text><path d="M142 70 V88" stroke="#A3402F" stroke-width="1.6"/><text x="150" y="160" text-anchor="middle" font-size="13" fill="#A3402F" font-weight="600">in between, the plant does not know</text></svg>""",
"berty": """<svg viewBox="0 0 300 220" role="img" aria-label="A laboratory Berty reactor: a small stirred vessel with a basket of catalyst, gas in and gas out to an analyzer."><g fill="none" stroke="#13252E" stroke-width="2.5" stroke-linejoin="round"><rect x="100" y="50" width="100" height="130" rx="14" fill="#fff"/><path d="M30 80 H100"/><path d="M200 150 H270"/><path d="M150 50 V26"/><path d="M134 26 H166"/></g>
<rect x="122" y="92" width="56" height="42" fill="#E6F2F3" stroke="#0C7383" stroke-width="2"/><g fill="#fff" stroke="#0C7383" stroke-width="1.4"><circle cx="134" cy="104" r="5"/><circle cx="150" cy="104" r="5"/><circle cx="166" cy="104" r="5"/><circle cx="142" cy="120" r="5"/><circle cx="158" cy="120" r="5"/></g>
<g class="spin" style="transform-origin:150px 158px"><path d="M132 158 H168 M150 148 V168" stroke="#13252E" stroke-width="3" stroke-linecap="round"/></g><path d="M150 50 V148" stroke="#13252E" stroke-width="1.6"/>
<g fill="#13252E"><path d="M100 80 l-10 -5 v10z"/><path d="M270 150 l-10 -5 v10z"/></g><g font-size="13" fill="#55696F"><text x="26" y="70">syngas in</text><text x="212" y="140">methanol</text><text x="150" y="202" text-anchor="middle">basket of catalyst, stirred gas</text></g></svg>""",
"fcc": """<svg viewBox="0 -10 360 276" role="img" aria-label="An FCC unit: hot catalyst lifts the feed up the riser, the products leave the reactor to the fractionator, the spent catalyst is stripped and its coke is burnt off with air in the regenerator, and the hot catalyst returns to the riser.">
<path d="M30 176 H126 V200 Q126 222 92 222 H64 Q30 222 30 200 Z" fill="#F5EBDC"/>
<g fill="none" stroke="#13252E" stroke-width="2.5" stroke-linejoin="round"><rect x="30" y="112" width="96" height="110" rx="32"/><rect x="160" y="30" width="84" height="88" rx="28" fill="#fff"/><rect x="184" y="118" width="36" height="52" fill="#fff"/>
<path d="M310 236 V52 H244"/><path d="M296 236 V66 H244"/><path d="M296 236 H310"/><path d="M78 222 V246"/><path d="M78 112 V88"/><path d="M202 30 V12 H262"/><path d="M352 214 H310"/></g>
<g stroke="#B9C8CD" stroke-width="1.6"><path d="M188 132 H216"/><path d="M188 144 H216"/><path d="M188 156 H216"/></g>
<g fill="#13252E"><path d="M262 12 l-10 -5 v10z"/><path d="M310 214 l10 -5 v10z"/><path d="M78 222 l-5 10 h10z"/><path d="M78 88 l-5 10 h10z"/></g>
<path class="flowline" d="M303 232 V59 H246" fill="none" stroke="#0C7383" stroke-width="3"/>
<path class="flowline" d="M202 170 C202 204 160 168 128 164" fill="none" stroke="#9C6414" stroke-width="3"/>
<path class="flowline" d="M112 218 C140 252 250 250 296 230" fill="none" stroke="#0C7383" stroke-width="3"/>
<g font-size="12.5" fill="#55696F"><text x="78" y="150" text-anchor="middle" font-weight="600" fill="#13252E">regenerator</text><text x="202" y="72" text-anchor="middle" font-weight="600" fill="#13252E">reactor</text><text x="226" y="148">stripper</text><text x="318" y="140">riser</text><text x="352" y="204" text-anchor="end">feed</text><text x="268" y="16">products</text><text x="88" y="258">air</text><text x="88" y="98">flue gas</text></g>
<g font-size="12" font-weight="600"><text x="78" y="196" text-anchor="middle" fill="#9C6414">coke burns off</text><text x="170" y="204" text-anchor="middle" fill="#9C6414">spent catalyst</text><text x="204" y="262" text-anchor="middle" fill="#0C7383">hot catalyst</text></g></svg>""",
}

def _f(inner, label):
    return '<svg viewBox="0 0 300 170" role="img" aria-label="%s">%s</svg>' % (label, inner)
_T = 'font-size="13" fill="#55696F"'
ART.update({
"col": _f('<g fill="none" stroke="#13252E" stroke-width="2.5"><rect x="120" y="14" width="46" height="130" rx="23" fill="#fff"/><path d="M60 80 H120"/><path d="M143 144 V158 H230"/></g><g stroke="#B9C8CD" stroke-width="1.6" stroke-dasharray="4 4"><path d="M128 44 H158"/><path d="M128 64 H158"/><path d="M128 84 H158"/><path d="M128 104 H158"/><path d="M128 124 H158"/></g><circle cx="196" cy="108" r="15" fill="#fff" stroke="#0C7383" stroke-width="2"/><path d="M166 108 H181" stroke="#0C7383" stroke-width="2"/><text x="196" y="113" text-anchor="middle" font-size="12" font-weight="700" fill="#0C7383">TI</text><text x="60" y="72" %s>feed</text><text x="236" y="162" %s>bottoms</text><text x="218" y="100" %s>seen every second</text>' % (_T,_T,_T), "A distillation column with a tray temperature that is seen every second."),
"labwait": _f('<path d="M24 60 H276" stroke="#DCE5E7" stroke-width="2"/><g fill="#fff" stroke="#9C6414" stroke-width="2.5"><circle cx="50" cy="60" r="8"/><circle cx="176" cy="60" r="8"/></g><g fill="#D29A3A"><rect x="104" y="52" width="16" height="16" rx="3"/><rect x="230" y="52" width="16" height="16" rx="3"/></g><path d="M60 60 H102 M186 60 H228" stroke="#D29A3A" stroke-width="2.5" stroke-dasharray="6 5"/><text x="50" y="38" text-anchor="middle" font-size="12.5" fill="#9C6414" font-weight="600">sample</text><text x="112" y="38" text-anchor="middle" font-size="12.5" fill="#9C6414" font-weight="600">result</text><text x="82" y="88" text-anchor="middle" %s>1–3 h</text><path d="M112 110 V120 H176 V110" fill="none" stroke="#A3402F" stroke-width="1.8"/><text x="150" y="146" text-anchor="middle" font-size="13" fill="#A3402F" font-weight="600">a change can wait 4–8 h to be seen</text>' % _T, "A sample is taken once a shift and the result comes one to three hours later."),
"margin": _f('<path d="M30 40 H270" stroke="#A3402F" stroke-width="2" stroke-dasharray="7 5"/><text x="270" y="32" text-anchor="end" font-size="12.5" fill="#A3402F" font-weight="600">the limit</text><path class="grow" d="M30 120 C70 112 100 126 140 118 S220 110 270 120" fill="none" stroke="#13252E" stroke-width="2.5" pathLength="1"/><path d="M150 46 V112 M144 54 l6 -8 l6 8 M144 104 l6 8 l6 -8" fill="none" stroke="#9C6414" stroke-width="2"/><text x="160" y="84" font-size="13" fill="#9C6414" font-weight="600">a wide gap, paid in steam</text><text x="30" y="146" %s>where the operator runs</text>' % _T, "The operator runs far below the limit and pays for the gap in steam."),
"loopv": _f('<g fill="none" stroke="#13252E" stroke-width="2.5"><path d="M20 120 H126"/><path d="M174 120 H280"/><path d="M126 104 L174 136 V104 L126 136 Z" fill="#fff"/><path d="M150 120 V92"/><path d="M130 92 A20 16 0 0 1 170 92 Z" fill="#fff"/></g><circle cx="150" cy="40" r="17" fill="#fff" stroke="#0C7383" stroke-width="2"/><text x="150" y="45" text-anchor="middle" font-size="12" font-weight="700" fill="#0C7383">FIC</text><path d="M150 57 V76" stroke="#0C7383" stroke-width="2" stroke-dasharray="5 4"/><text x="182" y="98" font-size="13" fill="#A3402F" font-weight="600">sticks, then jumps</text><text x="20" y="150" %s>hundreds of loops like this one</text>' % _T, "A control valve that sticks and then jumps."),
"spread": _f('<g fill="#fff" stroke="#13252E" stroke-width="2"><circle cx="60" cy="86" r="16" fill="#F5EBDC" stroke="#9C6414"/><circle cx="130" cy="44" r="12"/><circle cx="134" cy="124" r="12"/><circle cx="196" cy="34" r="12"/><circle cx="204" cy="88" r="12"/><circle cx="198" cy="140" r="12"/><circle cx="258" cy="62" r="12"/><circle cx="260" cy="118" r="12"/></g><g fill="none" stroke="#9C6414" stroke-width="1.6" stroke-dasharray="4 4" class="mv"><path d="M76 80 L118 50"/><path d="M76 92 L122 120"/><path d="M142 42 L184 36"/><path d="M142 50 L192 84"/><path d="M146 126 L186 138"/><path d="M216 84 L246 66"/><path d="M216 94 L248 114"/></g><text x="60" y="124" text-anchor="middle" font-size="12.5" fill="#9C6414" font-weight="600">one source</text><text x="230" y="164" text-anchor="middle" %s>the rest are victims</text>' % _T, "One faulty loop spreads its oscillation to many others."),
"wrongfix": _f('<path class="grow" d="M24 60 l14 -22 l14 44 l14 -44 l14 44 l14 -44 l14 22" fill="none" stroke="#13252E" stroke-width="2.2" pathLength="1"/><path d="M130 60 H160 M152 53 l8 7 l-8 7" fill="none" stroke="#9C6414" stroke-width="2"/><path class="grow" d="M176 60 l22 -22 l22 44 l22 -44 l22 22" fill="none" stroke="#13252E" stroke-width="2.2" pathLength="1"/><text x="66" y="110" text-anchor="middle" %s>before retuning</text><text x="220" y="110" text-anchor="middle" %s>after: only slower</text><text x="150" y="146" text-anchor="middle" font-size="13" fill="#A3402F" font-weight="600">retuning does not free a stuck valve</text>' % (_T,_T), "Retuning only slows the cycle of a sticking valve."),
"mem": _f('<g fill="none" stroke="#13252E" stroke-width="2.5"><rect x="60" y="56" width="180" height="40" rx="20" fill="#fff"/><path d="M14 76 H60"/><path d="M240 76 H286"/><path d="M150 96 V136 H96"/></g><g stroke="#0C7383" stroke-width="2"><path d="M84 62 V90"/><path d="M108 62 V90"/><path d="M132 62 V90"/><path d="M156 62 V90"/><path d="M180 62 V90"/><path d="M204 62 V90"/></g><text x="14" y="66" %s>seawater</text><text x="286" y="66" text-anchor="end" %s>fresh water</text><text x="92" y="150" text-anchor="end" %s>brine</text><text x="150" y="40" text-anchor="middle" %s>salt stays behind the membrane</text>' % (_T,_T,_T,_T), "Seawater is pushed through membranes; fresh water passes and brine leaves."),
"foul": _f('<path d="M36 20 V140 H284" fill="none" stroke="#13252E" stroke-width="2"/><text x="40" y="16" %s>pressure drop</text><path class="grow" d="M36 124 L110 92 L110 124 L190 84 L190 124 L270 70" fill="none" stroke="#0C7383" stroke-width="3" pathLength="1"/><path d="M36 76 H284" stroke="#A3402F" stroke-width="1.6" stroke-dasharray="6 5"/><text x="284" y="70" text-anchor="end" font-size="12.5" fill="#A3402F" font-weight="600">cleaning limit</text><text x="110" y="156" text-anchor="middle" font-size="12.5" fill="#9C6414" font-weight="600">cleaning</text><text x="190" y="156" text-anchor="middle" font-size="12.5" fill="#9C6414" font-weight="600">cleaning</text>' % _T, "The pressure drop rises as the membrane fouls and falls after each cleaning."),
"sun": _f('<circle cx="70" cy="56" r="20" fill="#F5EBDC" stroke="#9C6414" stroke-width="2"/><g stroke="#9C6414" stroke-width="2" stroke-linecap="round"><path d="M70 24 V16"/><path d="M70 96 V88"/><path d="M38 56 H30"/><path d="M110 56 H102"/><path d="M47 33 L42 28"/><path d="M93 33 L98 28"/></g><path d="M30 140 H284" stroke="#13252E" stroke-width="2"/><path class="grow" d="M40 140 C90 140 100 60 150 60 S210 140 270 140" fill="none" stroke="#D29A3A" stroke-width="3" pathLength="1"/><path d="M40 108 H270" stroke="#0C7383" stroke-width="2.5" stroke-dasharray="7 5"/><text x="274" y="102" text-anchor="end" font-size="12.5" fill="#0C7383" font-weight="600">the plant, day and night</text><text x="150" y="50" text-anchor="middle" font-size="12.5" fill="#9C6414" font-weight="600">the sun, only by day</text>', "The sun gives power by day only; the plant needs it day and night."),
"pumpok": _f('<g fill="none" stroke="#13252E" stroke-width="2.5"><rect x="40" y="62" width="70" height="52" rx="8" fill="#fff"/><circle cx="160" cy="88" r="34" fill="#fff"/><path d="M110 88 H126"/><path d="M30 130 H220"/></g><g class="spin" style="transform-origin:160px 88px"><path d="M160 88 l20 -8 M160 88 l-16 14 M160 88 l-4 -22" stroke="#0C7383" stroke-width="3" stroke-linecap="round"/></g><text x="236" y="80" font-size="13" fill="#2C7A55" font-weight="600">healthy</text><text x="236" y="98" %s>for years</text><text x="30" y="154" %s>a pump rarely fails</text>' % (_T,_T), "A pump runs healthy for years and rarely fails."),
"norec": _f('<g fill="#0C7383">' + "".join('<rect x="%d" y="%d" width="9" height="9" rx="2"/>' % (30 + 13 * (i % 18), 34 + 13 * (i // 18)) for i in range(72)) + '</g><rect x="264" y="34" width="9" height="9" rx="2" fill="#A3402F"/><text x="30" y="106" %s>hours of healthy sound</text><text x="272" y="64" text-anchor="end" font-size="12.5" fill="#A3402F" font-weight="600">a fault: almost never recorded</text><text x="150" y="146" text-anchor="middle" font-size="13" fill="#13252E" font-weight="600">so the model learns the healthy sound only</text>' % _T, "Many hours of healthy sound and almost no recordings of a fault."),
"score": _f('<path d="M30 124 H270" stroke="#13252E" stroke-width="2"/><g fill="#0C7383"><circle cx="60" cy="124" r="6"/><circle cx="78" cy="124" r="6"/><circle cx="92" cy="124" r="6"/><circle cx="108" cy="124" r="6"/><circle cx="126" cy="124" r="6"/></g><circle cx="236" cy="124" r="8" fill="#A3402F"/><path d="M170 96 V150" stroke="#9C6414" stroke-width="2" stroke-dasharray="6 5"/><text x="92" y="100" text-anchor="middle" %s>healthy clips: close</text><text x="236" y="100" text-anchor="middle" font-size="12.5" fill="#A3402F" font-weight="600">far: an alarm</text><text x="150" y="40" text-anchor="middle" font-size="13" fill="#13252E" font-weight="600">anomaly score = distance from healthy</text><text x="270" y="150" text-anchor="end" %s>score</text>' % (_T,_T), "Each clip gets a score: its distance from what the model knows as healthy."),
})

JS = r"""
<script>
(function(){
/* the mimic: pellets lose activity, a control run is rare, the sensor follows */
var pel=[].slice.call(document.querySelectorAll(".mimic .pid g circle")).filter(function(c){return c.getAttribute("r")==="7";});
pel.forEach(function(c){c.classList.add("pel");});
var W=600,H=92,N=150,truth=[],old=[],ai=[],t=0,a=1,held=1,svg=document.getElementById("trend");
function path(v,c,w,d){return '<polyline fill="none" stroke="'+c+'" stroke-width="'+w+'"'+(d?' stroke-dasharray="'+d+'"':'')+' points="'+v.map(function(y,i){return (W-(v.length-1-i)*(W/N)).toFixed(1)+","+(H-8-(y-0.3)/0.75*(H-16)).toFixed(1);}).join(" ")+'"/>';}
function tick(){t++;a-=0.0042+0.002*Math.sin(t/9);var fresh=false;if(a<0.42){a=1;fresh=true;}
  if(t%34===0||fresh){held=a;}
  truth.push(a);old.push(held);ai.push(a+0.018*Math.sin(t*1.7)+0.012*Math.cos(t*0.6));
  [truth,old,ai].forEach(function(v){if(v.length>N)v.shift();});
  svg.innerHTML=path(old,"#D29A3A",2,"5 4")+path(truth,"#13252E",1.6)+path(ai,"#0C7383",2.6);
  document.getElementById("rt").textContent=a.toFixed(2);document.getElementById("ro").textContent=held.toFixed(2);document.getElementById("ra").textContent=ai[ai.length-1].toFixed(2);
  var dead=Math.round((1-a)/0.58*pel.length*0.8);pel.forEach(function(c,i){c.setAttribute("fill",(i*7%pel.length)<dead?"#C9A66B":"#FFFFFF");});
}
if(svg){for(var i=0;i<N;i++)tick();setInterval(tick,140);}

/* take the seat */
var S=document.getElementById("seat");
if(S){var R=JSON.parse(S.querySelector("script[type='application/json']").textContent),k=0,log=[],play=S.querySelector(".play"),end=S.querySelector(".end");
  function fv(r,v){return (r.sign&&v>0?"+":"")+v.toFixed(r.dp==null?1:r.dp)+(r.unit||"");}
  function trend(m){var W=300,H=110,P=function(v,o){return v.map(function(y,i){return (6+i*(W-12)/(v.length-1)).toFixed(1)+","+(o+40-y*36).toFixed(1);}).join(" ");};
    return '<svg viewBox="0 0 '+W+' '+H+'" preserveAspectRatio="none" role="img" aria-label="Controller output and measurement"><polyline fill="none" stroke="#0C7383" stroke-width="1.8" points="'+P(m.op,6)+'"/><polyline fill="none" stroke="#13252E" stroke-width="1.8" points="'+P(m.pv,58)+'"/></svg><span style="font-size:13px;color:#55696F"><b style="color:#0C7383">—</b> controller output &nbsp; <b style="color:#13252E">—</b> measurement</span>';}
  function head(r){return '<p class="round">Round '+(k+1)+' of '+R.rounds.length+(r.tag?' · '+r.tag:'')+'</p><p class="brief">'+r.brief+'</p><p class="ask">'+r.ask+'</p>';}
  function nextBtn(){var nx=play.querySelector("#next");nx.hidden=false;nx.textContent=k<R.rounds.length-1?"Next":"See the result";nx.addEventListener("click",function(){k++;if(k<R.rounds.length)load();else finish();});}
  function slider(r){var lo=r.min,hi=r.max,val,locked=false,X=function(v){return 100*(v-lo)/(hi-lo);};
    var h=head(r)+'<div class="scale"><div class="rail"></div>';for(var v=lo;v<=hi+1e-9;v+=r.tick){h+='<div class="tick" style="left:'+X(v)+'%"></div><div class="tl" style="left:'+X(v)+'%">'+fv({sign:r.sign,dp:r.tdp||0,unit:""},v)+'</div>';}
    h+=(r.ref?'<div class="mk lab" style="left:'+X(r.ref.value)+'%"><i></i><em>'+r.ref.label+' '+fv(r,r.ref.value)+'</em></div>':'')+'<div class="mk real hide"><i></i><em></em></div>'+(r.ai?'<div class="mk ai hide"><i></i><em></em></div>':'')+'<div class="mk you" tabindex="0" role="slider" aria-label="Your answer"><i></i><em></em></div></div>';
    h+='<div class="seatrow"><button class="btn primary" id="lock" type="button">Lock it in</button><button class="btn primary" id="next" type="button" hidden></button></div><p class="verdict" aria-live="polite">Drag the dark marker to your answer, then lock it in.</p>';
    play.innerHTML=h;var sc=play.querySelector(".scale"),you=sc.querySelector(".you"),real=sc.querySelector(".real"),aim=sc.querySelector(".ai");
    function set(v){var st=r.step||0.1;val=Math.max(lo,Math.min(hi,Math.round(v/st)*st));you.style.left=X(val)+"%";you.querySelector("em").textContent="you "+fv(r,val);}
    set(r.start==null?(lo+hi)/2:r.start);
    function mv(ev){if(locked)return;var bb=sc.getBoundingClientRect();set(lo+(hi-lo)*(ev.clientX-bb.left)/bb.width);}
    var drag=false;sc.addEventListener("pointerdown",function(ev){drag=true;mv(ev);});window.addEventListener("pointermove",function(ev){if(drag)mv(ev);});window.addEventListener("pointerup",function(){drag=false;});
    you.addEventListener("keydown",function(ev){if(locked)return;var st=r.step||0.1;if(ev.key==="ArrowLeft")set(val-st);if(ev.key==="ArrowRight")set(val+st);});
    play.querySelector("#lock").addEventListener("click",function(){locked=true;var me=Math.abs(val-r.real.value);
      real.style.left=X(r.real.value)+"%";real.querySelector("em").textContent=r.real.label+" "+fv(r,r.real.value);real.classList.remove("hide");
      var t=r.real.say+" "+fv(r,r.real.value)+". You were "+fv({dp:r.dp,unit:r.unit},me)+" away";
      if(r.ai){aim.style.left=X(r.ai.value)+"%";aim.querySelector("em").textContent=r.ai.label+" "+fv(r,r.ai.value);setTimeout(function(){aim.classList.remove("hide");},500);
        var ae=Math.abs(r.ai.value-r.real.value);t+=", "+r.ai.label+" "+ae.toFixed(2)+(r.ref?", "+r.ref.label+" "+fv({dp:r.dp,unit:""},Math.abs(r.ref.value-r.real.value)):"")+". "+(me<ae?"You beat the model on this one.":"The model was closer.");}else{t+=".";}
      play.querySelector(".verdict").textContent=t+(r.after?" "+r.after:"");log.push({q:r.short,you:fv(r,val),ans:fv(r,r.real.value),d:me});play.querySelector("#lock").hidden=true;nextBtn();});}
  function pick(r){var o=r.options.slice();if(Math.random()<0.5)o.reverse();
    var h=head(r)+'<div class="opts">'+o.map(function(x,i){return '<div class="opt" data-i="'+i+'"><span class="nm">'+String.fromCharCode(65+i)+(x.name?' · '+x.name:'')+'</span>'+(x.trend?trend(x.trend):'')+(x.audio?'<audio controls preload="none" src="'+x.audio+'"></audio>':'')+'<button class="btn choose" type="button">'+r.choose+'</button><span class="rev"></span></div>';}).join("")+'</div><div class="seatrow"><button class="btn primary" id="next" type="button" hidden></button></div><p class="verdict" aria-live="polite">'+r.hint+'</p>';
    play.innerHTML=h;play.querySelectorAll(".opt").forEach(function(el){el.querySelector(".choose").addEventListener("click",function(){var mine=o[+el.dataset.i];
      play.querySelectorAll(".opt").forEach(function(e2){var x=o[+e2.dataset.i];e2.classList.add(x.correct?"right":"wrong");e2.querySelector(".rev").textContent=x.reveal;e2.querySelector(".choose").hidden=true;});
      play.querySelectorAll("audio").forEach(function(au){au.pause();});
      play.querySelector(".verdict").textContent=(mine.correct?"Correct. ":"Not this one. ")+r.after;log.push({q:r.short,you:mine.correct?"right":"wrong",ans:r.answer,ok:mine.correct});nextBtn();});});}
  function load(){(R.mode==="pick"?pick:slider)(R.rounds[k]);}
  function finish(){play.hidden=true;end.hidden=false;var msg;
    if(R.mode==="pick"){var n=log.filter(function(x){return x.ok;}).length;msg="You got "+n+" of "+log.length+". "+R.endmsg;}
    else if(R.avg){var avg=log.reduce(function(x,y){return x+y.d;},0)/log.length;end.querySelector("#sy").textContent=avg.toFixed(2);msg=(avg<R.avg?"You beat the model over the three rounds. ":"Over the three rounds the model was closer. ")+R.endmsg;}
    else{msg=R.endmsg;}
    end.querySelector("#msg").textContent=msg;end.querySelector(".tally").innerHTML=log.map(function(x){return '<div><span>'+x.q+'</span><b>you: '+x.you+'</b><b class="ans">answer: '+x.ans+'</b></div>';}).join("");}
  end.querySelector("#again").addEventListener("click",function(){k=0;log=[];play.hidden=false;end.hidden=true;load();});
  load();}

/* faceplates drive the shared question panel */
var plates=[].slice.call(document.querySelectorAll(".plate")),tabs=function(){return document.querySelectorAll(".qx .tab");};
plates.forEach(function(p,i){p.addEventListener("click",function(){plates.forEach(function(q,j){q.setAttribute("aria-selected",j===i?"true":"false");});tabs()[i].click();
  if(p.dataset.scroll!=="0")document.querySelector(".qx").scrollIntoView({behavior:"smooth",block:"nearest"});});});
var io=new IntersectionObserver(function(es){es.forEach(function(x){if(x.isIntersecting){x.target.querySelectorAll(".cols2 i").forEach(function(b){b.style.height=b.dataset.h+"%";});}});},{threshold:.3});
var pl=document.querySelector(".plates");if(pl)io.observe(pl);
var st=[].slice.call(document.querySelectorAll(".top a.step")),spy=new IntersectionObserver(function(es){es.forEach(function(x){if(x.isIntersecting){st.forEach(function(a){a.classList.toggle("on",a.getAttribute("href")==="#"+x.target.id);});}});},{rootMargin:"-45% 0px -50% 0px"});
document.querySelectorAll("main section").forEach(function(s){spy.observe(s);});
var seen=new IntersectionObserver(function(es){es.forEach(function(x){if(x.isIntersecting)x.target.classList.add("seen");});},{threshold:.35});document.querySelectorAll(".sc").forEach(function(s){seen.observe(s);});
document.querySelectorAll(".fbtn").forEach(function(f){f.addEventListener("click",function(){document.querySelectorAll(".fbtn").forEach(function(g){g.setAttribute("aria-pressed",g===f?"true":"false");});
  document.querySelectorAll(".so").forEach(function(s){s.classList.toggle("dim",f.dataset.u!=="all"&&s.dataset.u!==f.dataset.u);});});});
document.querySelectorAll(".pr").forEach(function(r){var t=function(){var on=r.classList.toggle("on");r.setAttribute("aria-checked",on);};r.addEventListener("click",t);r.addEventListener("keydown",function(ev){if(ev.key===" "||ev.key==="Enter"){ev.preventDefault();t();}});});
})();
</script>
"""

def bp_gh(p):
    return p["repo"] + "/"

def page(p):
    art = (HERE / "art" / (p["slug"] + ".svg")).read_text()
    art = art.replace('<g fill="none" stroke="#13252E" stroke-width="2.5" stroke-linejoin="round">', '<g fill="none" stroke="#13252E" stroke-width="2.5" stroke-linejoin="round" class="proc">', 1)
    V = p["questions"]["views"]
    plates = ""
    for i, v in enumerate(V):
        c, o = v["plate"]["compare"], v["plate"]["ours"]
        top = max(c[1], o[1])
        plates += ('<button class="plate" type="button" aria-selected="%s"><span class="tag">%s-AY</span><span class="nm">%s</span>'
                   '<span class="cols2"><i class="c" data-h="%.0f"></i><i class="o" data-h="%.0f"></i></span>'
                   '<span class="pv"><span><span>%s</span>%s</span><span class="o"><span>%s</span>%s</span></span><span class="gain">%s</span></button>'
                   % ("true" if i == 0 else "false", v["badge"], e(v["q"]), 100 * c[1] / top, 100 * o[1] / top, e(c[0]), e(c[2]), e(o[0]), e(o[2]), e(v["plate"]["gain"])))
    data = json.dumps(V, ensure_ascii=False).replace("</", "<\\/")
    seat = json.dumps(p["seat"], ensure_ascii=False)
    alarms = "".join('<div class="alarm"><span class="p">LIMIT</span><span class="t">%s</span><span>%s</span></div>' % (e(t), rich(x)) for t, x in p["alarms"])
    links = "".join(bp.link(l) for l in p["links"])
    js2 = bp.JS2
    facts = "".join("<div><b>%s</b><span>%s</span></div>" % (e(a), e(c)) for a, c in p["facts"])
    problem = ('<section id="problem"><div class="sh"><span>1</span><h2>%s</h2></div><p class="intro">%s</p><div class="story">%s</div></section>'
               % (e(p["story"]["title"]), rich(p["story"]["intro"]), "".join('<div class="sc">%s<h3>%s</h3><p>%s</p></div>' % (ART[s["art"]], e(s["title"]), rich(s["text"])) for s in p["story"]["steps"])))
    units = "".join('<div class="unit">%s<div><h3>%s</h3><p>%s</p><ul>%s</ul></div></div>' % (ART[u["art"]], e(u["title"]), rich(u["text"]), "".join("<li>%s</li>" % rich(x) for x in u["points"])) for u in p.get("units", []))
    srcs = "".join('<div class="so" data-u="%s"><span class="for">%s</span><h3>%s</h3><p class="ref">%s</p><p class="big">%s</p><p class="unitl">%s</p><span class="lic%s">%s</span></div>'
                   % (s["u"], e(s["for"]), e(s["title"]), e(s["ref"]), e(s["big"]), e(s["unit"]), "" if s.get("in", True) else " no", e(s["lic"])) for s in p["sources"])
    filt = ('<div class="filter">%s</div>' % "".join('<button class="fbtn" type="button" aria-pressed="%s" data-u="%s">%s</button>' % ("true" if i == 0 else "false", e(k), e(l)) for i, (k, l) in enumerate(p["filters"]))) if p.get("filters") else ""
    datasec = ('<section id="data"><div class="sh"><span>3</span><h2>%s</h2></div><p class="intro">%s</p>%s%s<div class="sources">%s</div></section>'
               % (e(p["datatitle"]), rich(p["dataintro"]), ('<div class="units">%s</div>' % units) if units else "", filt, srcs))
    plantsec = ('<section id="plant"><div class="sh"><span>5</span><h2>%s</h2></div><p class="intro">%s</p><div class="plant">%s</div></section>'
                % (e(p["plant"]["title"]), rich(p["plant"]["intro"]), "".join('<div class="pr" role="checkbox" aria-checked="false" tabindex="0"><span class="box">✓</span><span><b>%s</b><br><span>%s</span></span><span class="gets">→ %s</span></div>' % (e(a), e(t), e(g)) for a, t, g in p["plant"]["rows"])))
    code = "".join('<a class="cd" href="%s"><code>%s</code><h3>%s</h3><p>%s</p></a>' % (e(x[3] if len(x) > 3 else bp_gh(p) + x[0]), e(x[0]), e(x[1]), e(x[2])) for x in p["code"])
    live = ('<div class="live"><div class="read t"><span>true activity</span><b id="rt">–</b></div><div class="read o"><span>last control run</span><b id="ro">–</b></div><div class="read a"><span>AI sensor, now</span><b id="ra">–</b></div></div>'
            '<svg id="trend" class="trend" viewBox="0 0 600 92" preserveAspectRatio="none" aria-hidden="true"></svg>') if p["console"].get("live") else ""
    acts = "".join('<a class="btn%s" href="%s">%s</a>' % (" primary" if i == 0 else "", e(x["href"]), e(x["label"])) for i, x in enumerate([{"label": p["seat"]["cta"], "href": "#seat"}] + p["actions"]))
    boxes = ('<div class="score">%s</div>' % "".join('<div class="%s"><span>%s</span><b%s>%s</b></div>' % (x[2], e(x[0]), ' id="sy"' if x[1] == "you" else "", "–" if x[1] == "you" else e(x[1])) for x in p["seat"]["boxes"])) if p["seat"].get("boxes") else ""
    xcss = (bp.extra(p, ".css") + ".embed .top,.embed .facts{display:none}section#try h2{margin-bottom:6px}") if p.get("extra") else ""
    xhtml = bp.extra(p, ".html").split('<section aria-labelledby="why-h">')[0] if p.get("extra") else ""
    url = bp.BASE + p["slug"] + "/"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(p["title"])} · chemai</title><meta name="description" content="{e(p["description"])}">
<meta property="og:title" content="{e(p["title"])}"><meta property="og:description" content="{e(p["description"])}">
<meta property="og:type" content="website"><meta property="og:url" content="{url}"><meta property="og:image" content="{url}og.png"><meta name="twitter:card" content="summary_large_image">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,100..900&display=swap" rel="stylesheet">
<style>{CSS}{xcss}</style>{bp.extra(p, ".head.html") if p.get("extra") else ""}</head>
<body><div class="wrap">
<div class="top"><a href="../"><span class="pulse"></span>chemai · Engineering in Motion</a><span class="sp"></span><a class="step" href="#problem"><b>1</b>Problem</a><a class="step" href="#seat"><b>2</b>Try it</a><a class="step" href="#data"><b>3</b>Data</a><a class="step" href="#work"><b>4</b>Questions</a><a class="step" href="#plant"><b>5</b>Plant</a><a class="step" href="#limits"><b>6</b>Limits</a><a class="step" href="#links"><b>7</b>Code</a></div>
<main>
<div class="hero">
  <div><p class="kicker">{e(p["console"]["kicker"])}</p><h1>{p["console"]["h1"]}</h1><p class="lede">{rich(p["lede"])}</p>
    <div class="actions">{acts}</div></div>
  <div class="mimic"><span class="cap">{e(p["console"]["mimic"])}</span>{art}{live}
    <p class="illus">{e(p["console"]["illus"])}</p></div>
</div>
<div class="facts">{facts}</div>
{problem}
<section id="seat"><div class="sh"><span>2</span><h2>{e(p["seat"]["title"])}</h2></div><p class="intro">{rich(p["seat"]["intro"])}</p>
  <div class="seat"><div class="play"></div>
   <div class="end" hidden><p class="round">Your result</p><p class="brief" id="msg"></p><div class="tally"></div>{boxes}
    <p class="view-note">{e(p["seat"]["note"])}</p><div class="seatrow" style="margin-top:14px"><button class="btn" id="again" type="button">Play again</button></div></div>
   <script type="application/json">{seat}</script></div>
</section>
{xhtml}
{datasec}
<section id="work"><div class="sh"><span>4</span><h2>{e(p["questions"]["title"])}</h2></div><p class="intro">{rich(p["questions"]["intro"])}</p>
  <div class="plates">{plates}</div>
  <div class="qx"><div class="tabs" role="tablist"></div><div class="qbody"></div><script type="application/json">{data}</script></div>
</section>
{plantsec}
<section id="limits"><div class="sh"><span>6</span><h2>Where the answers stop</h2></div><p class="intro">Every result here has a limit, and the limit is part of the result.</p><div class="alarms">{alarms}</div></section>
<section id="links"><div class="sh"><span>7</span><h2>The code, and where to go next</h2></div><p class="intro">{rich(p["codeintro"])}</p><div class="code">{code}</div><div class="keysnav" style="margin-top:18px">{links}</div></section>
</main>
<footer><p>{rich(p["footer"])}</p><p>Implementation assisted by AI tools; the engineering framing, interpretation and validation are the author's.</p></footer>
</div>{js2}{JS}{bp.extra(p, ".js.html") if p.get("extra") else ""}</body></html>"""

if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent
    for f in sorted((HERE / "content").glob("*.json")):
        p = json.loads(f.read_text())
        if "console" not in p: continue
        d = out / p["slug"]; d.mkdir(parents=True, exist_ok=True)
        (d / "index.html").write_text(page(p)); print("wrote", d / "index.html")
