"""The cards and the banner of the main README, drawn from the same content as the project pages.

    python site/build_cards.py      # writes site/cards/*.png (needs playwright)
"""
import json, pathlib, re
from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).resolve().parent
PICK = {1: (0, 1), 2: (3, 0), 3: (2, 0), 4: (3, 0), 5: (3, 1)}
CSS = """*{box-sizing:border-box;margin:0}body{width:1200px;height:627px;background:#fff;font-family:Archivo,Arial,sans-serif;color:#13252E;display:grid;grid-template-columns:1.02fr 1fr;border:2px solid #DCE5E7;border-radius:28px;overflow:hidden}
.l{padding:54px 40px 46px 60px;display:flex;flex-direction:column}.k{font:700 19px ui-monospace,Menlo,Consolas,monospace;letter-spacing:.12em;color:#0C7383}
h1{font-size:47px;line-height:1.06;font-weight:800;letter-spacing:-.02em;margin-top:20px}h1 em{font-style:normal;color:#0C7383}
.f{margin-top:auto;display:grid;grid-template-columns:1fr 1fr;gap:26px;border-top:2px solid #DCE5E7;padding-top:22px}.f b{display:block;font-size:40px;font-weight:400;letter-spacing:-.02em;line-height:1.05}.f span{display:block;font-size:17.5px;line-height:1.3;color:#55696F;margin-top:6px}
.r{background:#F5F9F9;display:grid;place-items:center;padding:26px 30px}.pid{width:100%;height:auto}.pid text{font-family:Archivo,Arial,sans-serif}.link-dots circle{fill:#F5F9F9;stroke:#0C7383;stroke-width:1.6}"""

def card(p):
    art = (HERE / "art" / (p["slug"] + ".svg")).read_text()
    a, b = (p["facts"][i] for i in PICK[p["number"]])
    return ('<style>%s</style><div class="l"><div class="k">PROJECT %02d</div><h1>%s</h1><div class="f"><div><b>%s</b><span>%s</span></div><div><b>%s</b><span>%s</span></div></div></div><div class="r">%s</div>'
            % (CSS, p["number"], p["console"]["h1"], a[0], a[1], b[0], b[1], art))

BANNER = """<style>*{box-sizing:border-box;margin:0}body{width:1600px;height:440px;background:#13252E;color:#fff;font-family:Archivo,Arial,sans-serif;display:grid;grid-template-columns:1.25fr 1fr;align-items:center;border-radius:28px;overflow:hidden}
.l{padding:0 0 0 72px}.k{font:700 20px ui-monospace,Menlo,Consolas,monospace;letter-spacing:.14em;color:#6FD0DC}h1{font-size:64px;line-height:1.03;font-weight:800;letter-spacing:-.02em;margin:18px 0 18px}h1 em{font-style:normal;color:#6FD0DC}
p{font-size:23px;line-height:1.45;color:#C9D8DC;max-width:26em}.r{padding:0 72px 0 40px}
.i{display:grid;grid-template-columns:64px 1fr;align-items:baseline;padding:15px 0;border-top:1px solid #2F4A55;font-size:27px;font-weight:600}.i:first-child{border-top:0}.i b{font:700 19px ui-monospace,Menlo,Consolas,monospace;letter-spacing:.1em;color:#6FD0DC}</style>
<div class="l"><div class="k">CHEMAI · ENGINEERING IN MOTION</div><h1>AI for process problems, <em>built by a chemical engineer</em></h1><p>Five projects on public data. Each starts from a question a plant actually asks, and says where its answer stops.</p></div><div class="r">%s</div>"""

if __name__ == "__main__":
    P = sorted((json.loads(f.read_text()) for f in (HERE / "content").glob("*.json")), key=lambda p: p["number"])
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        for p in P:
            pg = b.new_page(viewport={"width": 1200, "height": 627}); pg.set_content(card(p)); pg.wait_for_timeout(1700)
            pg.screenshot(path=str(HERE / "cards" / ("p%02d.png" % p["number"])), omit_background=True)
        tiles = "".join('<div class="i"><b>%02d</b>%s</div>' % (p["number"], p["title"]) for p in P)
        pg = b.new_page(viewport={"width": 1600, "height": 440}); pg.set_content(BANNER.replace("%s", tiles)); pg.wait_for_timeout(1700)
        pg.screenshot(path=str(HERE / "cards" / "banner.png"), omit_background=True)
        b.close()
