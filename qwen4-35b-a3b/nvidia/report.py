#!/usr/bin/env python3
"""Build a self-contained HTML report from a profiled benchmark run on an NVIDIA GPU.

Companion to bench.py and profile.sh in this folder (Linux, nvidia-smi).

Usage:  python3 report.py                 (newest run in logs/)
        python3 report.py 20261209-121215 (a specific run)
        python3 report.py <run> --baseline <older run>   (adds a before-vs-after section)
Reads logs/bench_<ts>.json and logs/profile_<ts>.csv, writes logs/report_<ts>.html.
Standard library only; the HTML has no external dependencies and works offline.
"""
import csv, glob, html, json, os, re, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")


def args():
    a = sys.argv[1:]
    base = None
    if "--baseline" in a:
        i = a.index("--baseline")
        base = a[i + 1]
        del a[i:i + 2]
    return (a[0] if a else None), base


def pick_run(ts=None):
    if ts:
        return ts
    runs = sorted(os.path.basename(p)[6:-5] for p in glob.glob(os.path.join(LOGS, "bench_*.json")))
    runs = [r for r in runs if os.path.exists(os.path.join(LOGS, f"profile_{r}.csv"))]
    if not runs:
        sys.exit("no logs/bench_<ts>.json with a matching profile_<ts>.csv found")
    return runs[-1]


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def clean(s):
    # Drop emoji and other pictographs from model text before it goes in the report.
    return re.sub(r"[\U0001F000-\U0001FFFF☀-➿️]", "", str(s)).strip()


# NVIDIA clock-event (throttle) reason bits reported by nvidia-smi.
THROTTLE_BITS = {0x4: "software power cap", 0x8: "hardware slowdown", 0x20: "software thermal slowdown",
                 0x40: "hardware thermal slowdown", 0x80: "power brake"}


def throttle_reasons(samples):
    seen = set()
    for s in samples:
        v = s.get("throttle_raw") or ""
        try:
            bits = int(v, 16)
        except ValueError:
            continue
        for b, name in THROTTLE_BITS.items():
            if bits & b:
                seen.add(name)
    return sorted(seen)


def main():
    ts_arg, base_ts = args()
    ts = pick_run(ts_arg)
    bench = json.load(open(os.path.join(LOGS, f"bench_{ts}.json")))
    base = {}
    if base_ts:
        base = {t["n"]: t for t in json.load(open(os.path.join(LOGS, f"bench_{base_ts}.json")))["tests"]
                if t["result"] != "ERROR"}
    rows = list(csv.DictReader(open(os.path.join(LOGS, f"profile_{ts}.csv"))))
    tests = bench["tests"]
    t0 = min(float(rows[0]["epoch"]), tests[0]["start"])

    samples = []
    for r in rows:
        s = {k: num(v) for k, v in r.items() if k not in ("throttle", "gpu_name")}
        s["t"] = s["epoch"] - t0
        s["cpu"] = (s["cpu_user"] or 0) + (s["cpu_sys"] or 0) if s["cpu_user"] is not None else None
        s["swap_gb"] = s["swap_used_mb"] / 1024 if s["swap_used_mb"] is not None else None
        s["throttle_raw"] = r.get("throttle") or ""
        samples.append(s)
    gpu_name = next((r.get("gpu_name") for r in rows if r.get("gpu_name")), "NVIDIA GPU")
    vram_total = next((s["gpu_mem_total_gb"] for s in samples if s["gpu_mem_total_gb"]), 80)
    ram_total = next((s["mem_total_gb"] for s in samples if s["mem_total_gb"]), None)
    has_power = any(s["gpu_power_w"] for s in samples)

    for t in tests:
        t["t0"], t["t1"] = t["start"] - t0, t["end"] - t0
        t["note"] = clean(t.get("note", ""))
        win = [s for s in samples if t["t0"] <= s["t"] <= t["t1"] + 0.5]
        pw = [s["gpu_power_w"] for s in win if s["gpu_power_w"]]
        t["avg_w"] = statistics.mean(pw) if pw else None
        t["energy_j"] = t["avg_w"] * (t["t1"] - t["t0"]) if pw else None
        t["tok_per_j"] = (t.get("g_n", 0) / t["energy_j"]) if t.get("energy_j") else None
        t["accept"] = (100 * t["draft_acc"] / t["draft_n"]) if t.get("draft_n") else None

    ok = [t for t in tests if t["result"] != "ERROR"]
    passed = [t for t in ok if t["result"] == "PASS"]
    failed = [t for t in tests if t["result"] != "PASS"]
    gen = [t for t in ok if t.get("g_n", 0) >= 20] or ok
    tg = [t["tg"] for t in gen]
    ttft = [t["ttft"] for t in ok]
    best_pp = max(ok, key=lambda t: t["pp"])
    slow_ttft = max(ok, key=lambda t: t["ttft"])
    last_end = max(t["t1"] for t in tests)
    first_start = min(t["t0"] for t in tests)
    before = samples[0]
    during = [s for s in samples if first_start <= s["t"] <= last_end]
    after = [s for s in samples if s["t"] > last_end + 0.5]

    def mx(k, ss=during):
        v = [s[k] for s in ss if s[k] is not None]
        return max(v) if v else None

    def mn(k, ss=during):
        v = [s[k] for s in ss if s[k] is not None]
        return min(v) if v else None

    def med(k, ss=during):
        v = [s[k] for s in ss if s[k] is not None]
        return statistics.median(v) if v else None

    swap_delta = (samples[-1]["swap_used_mb"] - before["swap_used_mb"]) if before["swap_used_mb"] is not None else 0
    gen_tests = [t for t in ok if t.get("g_n", 0) >= 100 and t.get("avg_w")]
    decode_w = statistics.median([t["avg_w"] for t in gen_tests]) if gen_tests else None
    tokj = statistics.median([t["tok_per_j"] for t in gen_tests]) if gen_tests else None
    idle_w = statistics.mean([s["gpu_power_w"] for s in after if s["gpu_power_w"] is not None]) if after and has_power else None
    dn = sum(t.get("draft_n") or 0 for t in ok)
    da = sum(t.get("draft_acc") or 0 for t in ok)
    throttles = throttle_reasons(during)

    # ---------------------------------------------------------------- findings
    F = []
    F.append(f"<b>{len(passed)} of {len(tests)} tests passed.</b> " + (
        "Failures: " + "; ".join(f"#{t['n']} {html.escape(t['test'])} ({html.escape(t['note'][:70])})" for t in failed) + "."
        if failed else "No failures."))
    if max(tg) - min(tg) < 0.1 * statistics.mean(tg):
        F.append(f"<b>Generation speed is flat at {statistics.mean(tg):.1f} tokens/s</b> (range {min(tg):.1f} to {max(tg):.1f}) "
                 "whatever the task. That usually means speculative decoding (MTP) is off or accepting little.")
    else:
        fast = max(gen, key=lambda t: t["tg"])
        slow = min(gen, key=lambda t: t["tg"])
        F.append(f"<b>Generation speed averages {statistics.mean(tg):.1f} tokens/s but depends on the task</b>: from "
                 f"{slow['tg']:.0f} t/s ({html.escape(slow['test'])}) to {fast['tg']:.0f} t/s ({html.escape(fast['test'])}). "
                 "This spread is the signature of speculative decoding (MTP): predictable output such as code, JSON and "
                 "tool calls gets several tokens accepted per step, free-form prose fewer.")
    if dn:
        F.append(f"<b>MTP accepted {100 * da / dn:.0f}% of drafted tokens</b> ({da:,} of {dn:,}). Above about 70% a longer "
                 "draft (MTP_N one higher) may pay off on this GPU; well below 50%, try a shorter one.")
    if base:
        pairs = [(base[t["n"]], t) for t in gen if t["n"] in base and base[t["n"]].get("g_n", 0) >= 20]
        if pairs:
            b_tg = statistics.mean(b["tg"] for b, _ in pairs)
            a_tg = statistics.mean(a["tg"] for _, a in pairs)
            ups = sorted(pairs, key=lambda p: p[1]["tg"] / p[0]["tg"], reverse=True)
            top = ", ".join(f"{html.escape(a['test'])} {b['tg']:.0f} to {a['tg']:.0f}" for b, a in ups[:3])
            low = ", ".join(f"{html.escape(a['test'])} {b['tg']:.0f} to {a['tg']:.0f}" for b, a in ups[-2:])
            F.insert(1, f"<b>Compared with run {base_ts}: average generation speed went from {b_tg:.1f} to {a_tg:.1f} tokens/s "
                        f"({(a_tg / b_tg - 1) * 100:+.0f}%).</b> Biggest gains: {top}. Smallest: {low}.")
    F.append(f"<b>Time to first token is short for normal prompts</b> (median {statistics.median(ttft):.2f} s) and grows with prompt "
             f"length: test #{slow_ttft['n']} waited {slow_ttft['ttft']:.1f} s to read {slow_ttft['p_n']:,} tokens. "
             f"Prompt reading peaked at <b>{best_pp['pp']:.0f} tokens/s</b>. Short prompts show low prompt speed only because "
             "fixed overhead dominates a handful of tokens.")
    if med("gpu_util") is not None:
        F.append(f"<b>GPU busy {med('gpu_util'):.0f}% of the time (median) during the run</b>, peak {mx('gpu_util'):.0f}%. "
                 f"Memory-controller load peaked at {mx('gpu_mem_util') or 0:.0f}%: token generation is limited by memory "
                 "bandwidth, so that number, not the SM load, shows how hard the card is working while writing.")
    if has_power:
        F.append(f"<b>Power:</b> about {decode_w or med('gpu_power_w'):.0f} W while generating, peak {mx('gpu_power_w'):.0f} W "
                 f"(usually while reading the long prompt), about {idle_w or 0:.0f} W idle afterwards"
                 + (f"; roughly <b>{tokj:.1f} generated tokens per joule</b>" if tokj else "") + ". "
                 f"Temperature peaked at {mx('gpu_temp_c') or 0:.0f} °C; SM clock ranged {mn('sm_clock_mhz') or 0:.0f} to "
                 f"{mx('sm_clock_mhz') or 0:.0f} MHz. "
                 + (f"<b>The GPU throttled</b> ({', '.join(throttles)}); see the speed tuning section of the guide."
                    if throttles else "No power or thermal throttling was reported."))
    F.append(f"<b>GPU memory:</b> {mx('gpu_mem_gb') or 0:.1f} of {vram_total:.0f} GB in use at peak "
             f"({100 * (mx('gpu_mem_gb') or 0) / vram_total:.0f}%). "
             + ("llama.cpp allocates what it needs at start, so this stays flat; the headroom can go to a longer context "
                "or more parallel slots." if (mx('gpu_mem_gb') or 0) < 0.9 * vram_total else
                "Nearly full: vLLM reserves most of the card for its cache by design, and on llama.cpp this means little "
                "room for a longer context."))
    if ram_total:
        F.append(f"<b>Host memory:</b> {mx('mem_used_gb') or 0:.1f} of {ram_total:.0f} GB used at peak, swap changed by "
                 f"{swap_delta:+.0f} MB" + (" (the host is short of RAM)." if swap_delta > 100 else "."))

    keys = ("t", "cpu", "gpu_util", "gpu_mem_util", "gpu_mem_gb", "gpu_power_w", "gpu_temp_c", "sm_clock_mhz",
            "mem_clock_mhz", "mem_used_gb", "swap_gb", "llama_cpu", "llama_rss_gb")
    data = {
        "samples": [{k: s.get(k) for k in keys} for s in samples],
        "tests": [{k: t.get(k) for k in ("n", "test", "result", "note", "t0", "t1", "ttft", "p_n", "g_n", "pp", "tg",
                                         "total", "avg_w", "energy_j", "tok_per_j", "accept")} for t in tests],
        "hasPower": has_power,
        "vram": vram_total,
        "ram": ram_total,
        "base": [{k: b.get(k) for k in ("n", "test", "result", "ttft", "pp", "tg", "total")} for b in base.values()],
        "baseName": base_ts or "",
    }

    kpis = [
        ("Tests passed", f"{len(passed)}/{len(tests)}", "failures explained below" if failed else ""),
        ("Generation speed", f"{statistics.mean(tg):.1f} t/s",
         (f"was {statistics.mean(b['tg'] for b in base.values()):.1f} t/s in {base_ts}; " if base else "")
         + f"range {min(tg):.0f} to {max(tg):.0f}"),
        ("Median TTFT", f"{statistics.median(ttft):.2f} s", f"max {slow_ttft['ttft']:.1f} s at {slow_ttft['p_n']:,} tokens"),
        ("Peak prompt speed", f"{best_pp['pp']:.0f} t/s", f"{best_pp['p_n']:,}-token prompt"),
    ]
    if dn:
        kpis.append(("MTP acceptance", f"{100 * da / dn:.0f}%", f"{da:,} of {dn:,} drafted tokens"))
    if has_power:
        kpis.append(("GPU power generating", f"{decode_w or med('gpu_power_w'):.0f} W",
                     f"peak {mx('gpu_power_w'):.0f} W, idle {idle_w or 0:.0f} W"))
        if tokj:
            kpis.append(("Efficiency", f"{tokj:.1f} tok/J", "generated tokens per joule (GPU only)"))
    kpis += [("GPU memory", f"{mx('gpu_mem_gb') or 0:.1f} GB", f"of {vram_total:.0f} GB"),
             ("Peak temperature", f"{mx('gpu_temp_c') or 0:.0f} °C", "throttled: " + (", ".join(throttles) or "no"))]

    out = os.path.join(LOGS, f"report_{ts}.html")
    page = TEMPLATE.replace("__DATA__", json.dumps(data)) \
        .replace("__TITLE__", html.escape(f"{bench.get('model', 'model')} on {gpu_name}, run {ts}")) \
        .replace("__KPIS__", "".join(f'<div class="kpi"><div class="kl">{a}</div><div class="kv">{b}</div><div class="ks">{c}</div></div>' for a, b, c in kpis)) \
        .replace("__FINDINGS__", "".join(f"<li>{f}</li>" for f in F))
    open(out, "w").write(page)
    print(out)


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{color-scheme:light;--page:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;
--band:rgba(11,11,11,.035);--border:rgba(11,11,11,.10);--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;
--good:#0aac23;--crit:#dc3c3d}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;
--grid:#303030;--axis:#474747;--band:rgba(255,255,255,.04);--border:rgba(255,255,255,.10);--s1:#338ced;--s2:#e76624;
--s3:#00a888;--s4:#d28e05;--s5:#e24d8b}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto;padding:28px 20px 60px}h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:32px 0 10px}
.sub{color:var(--ink2);margin:0 0 20px}
.kpis{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px}
.kpi{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:12px 14px}
.kl{color:var(--ink2);font-size:12px}.kv{font-size:24px;font-weight:600;margin:2px 0}.ks{color:var(--ink2);font-size:12px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:14px 16px;margin-bottom:12px;position:relative}
.card h3{margin:0;font-size:14px}.card p{margin:2px 0 6px;color:var(--ink2);font-size:12px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media(max-width:800px){.grid2{grid-template-columns:1fr}}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--ink2);margin-bottom:4px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
svg{display:block;width:100%;overflow:visible}svg text{fill:var(--ink2);font-size:11px;font-variant-numeric:tabular-nums}
.findings li{margin-bottom:8px}.findings{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:14px 18px 6px 34px;margin:0}
table{width:100%;border-collapse:collapse;background:var(--surface);border:1px solid var(--border);border-radius:10px;overflow:hidden;font-size:13px}
th,td{padding:7px 10px;text-align:right;border-bottom:1px solid var(--grid);font-variant-numeric:tabular-nums}
th:nth-child(2),td:nth-child(2),td:last-child,th:last-child{text-align:left}th{color:var(--ink2);font-weight:500}
.tag{display:inline-block;padding:0 7px;border-radius:9px;font-size:11px;font-weight:600;color:#fff}
.PASS{background:var(--good)}.FAIL,.ERROR{background:var(--crit)}
.tip{position:absolute;pointer-events:none;background:var(--surface);border:1px solid var(--border);border-radius:8px;
padding:7px 9px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.15);display:none;z-index:5;white-space:nowrap}
.tip b{font-weight:600}.tip i{display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:5px}
code{font-size:12px}
</style></head><body><main>
<h1>__TITLE__</h1>
<p class="sub">Shaded bands mark which test was running. Hover over any chart for exact values.</p>
<div class="kpis">__KPIS__</div>
<h2>What happened</h2>
<ul class="findings">__FINDINGS__</ul>
<div id="cmp"></div>
<h2>System activity over time</h2>
<div id="ts"></div>
<h2>Per-test performance</h2>
<div class="grid2"><div class="card" id="ttft"></div><div class="card" id="tg"></div></div>
<div class="grid2"><div class="card" id="pp"></div><div class="card" id="pw"></div></div>
<h2>Results table</h2>
<div id="tbl"></div>
</main>
<script>
const D=__DATA__;
const css=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const NS="http://www.w3.org/2000/svg";
function el(tag,attrs,parent){const e=document.createElementNS(NS,tag);for(const k in attrs)e.setAttribute(k,attrs[k]);if(parent)parent.appendChild(e);return e}
function nice(max){if(!max||max<=0)return 1;const p=Math.pow(10,Math.floor(Math.log10(max)));for(const m of[1,2,2.5,5,10])if(m*p>=max)return m*p;return 10*p}
function fmt(v,d=1){return v==null?"-":(+v).toFixed(d)}
function card(parent,title,desc,series){const c=document.createElement("div");c.className="card";
  c.innerHTML=`<h3>${title}</h3><p>${desc}</p>`+(series.length>1?`<div class="legend">${series.map(s=>`<span><i style="background:${css(s.c)}"></i>${s.name}</span>`).join("")}</div>`:"");
  parent.appendChild(c);return c}
function tipEl(c){const t=document.createElement("div");t.className="tip";c.appendChild(t);return t}

// Time-series chart: lines or stacked areas, one y-axis, test bands, crosshair tooltip.
function timeChart(parent,{title,desc,series,unit,stack=false,max=null,d=1,h=170,w=1100}){
  const S=D.samples, c=card(parent,title,desc,series), W=w, H=h, L=44, R=10, T=16, B=22;
  const svg=el("svg",{viewBox:`0 0 ${W} ${H}`},c), tmax=Math.max(S[S.length-1].t,...D.tests.map(t=>t.t1));
  const x=t=>L+(W-L-R)*t/tmax;
  const tot=S.map(s=>stack?series.reduce((a,se)=>a+(s[se.k]||0),0):Math.max(...series.map(se=>s[se.k]||0)));
  const ymax=max||nice(Math.max(...tot)*1.08), y=v=>T+(H-T-B)*(1-v/ymax);
  D.tests.forEach((t,i)=>{el("rect",{x:x(t.t0),y:T,width:Math.max(1,x(t.t1)-x(t.t0)),height:H-T-B,fill:i%2?"transparent":css("--band")},svg);
    const lb=el("text",{x:(x(t.t0)+x(t.t1))/2,y:T-4,"text-anchor":"middle"},svg);lb.textContent=t.n});
  for(let i=0;i<=4;i++){const v=ymax*i/4;el("line",{x1:L,x2:W-R,y1:y(v),y2:y(v),stroke:i?css("--grid"):css("--axis"),"stroke-width":1},svg);
    const tx=el("text",{x:L-6,y:y(v)+4,"text-anchor":"end"},svg);tx.textContent=(+v.toFixed(1))+(i==4?" "+unit:"")}
  for(let s=0;s<=tmax;s+=(W<800?20:10)){const tx=el("text",{x:x(s),y:H-6,"text-anchor":"middle"},svg);tx.textContent=s+"s"}
  if(stack){let base=S.map(()=>0);series.forEach(se=>{const top=S.map((s,i)=>base[i]+(s[se.k]||0));
      const pts=S.map((s,i)=>`${x(s.t)},${y(top[i])}`).concat(S.map((s,i)=>`${x(s.t)},${y(base[i])}`).reverse());
      el("polygon",{points:pts.join(" "),fill:css(se.c),stroke:css("--surface"),"stroke-width":1.5,"stroke-linejoin":"round"},svg);base=top})}
  else series.forEach(se=>{const pts=S.filter(s=>s[se.k]!=null).map(s=>`${x(s.t)},${y(s[se.k])}`);
      el("polyline",{points:pts.join(" "),fill:"none",stroke:css(se.c),"stroke-width":2,"stroke-linejoin":"round","stroke-linecap":"round"},svg)});
  const cross=el("line",{y1:T,y2:H-B,stroke:css("--axis"),"stroke-width":1,visibility:"hidden"},svg), tip=tipEl(c);
  const hit=el("rect",{x:L,y:T,width:W-L-R,height:H-T-B,fill:"transparent"},svg);
  hit.addEventListener("mousemove",ev=>{const r=svg.getBoundingClientRect(),px=(ev.clientX-r.left)*W/r.width,t=(px-L)/(W-L-R)*tmax;
    let i=0;S.forEach((s,j)=>{if(Math.abs(s.t-t)<Math.abs(S[i].t-t))i=j});const s=S[i];cross.setAttribute("x1",x(s.t));cross.setAttribute("x2",x(s.t));cross.setAttribute("visibility","visible");
    const test=D.tests.find(q=>s.t>=q.t0&&s.t<=q.t1);
    tip.innerHTML=`<b>${s.t.toFixed(1)} s</b>${test?" &middot; test "+test.n+": "+test.test:""}<br>`+series.map(se=>`<i style="background:${css(se.c)}"></i>${se.name}: <b>${fmt(s[se.k],d)}</b> ${unit}`).join("<br>");
    tip.style.display="block";const cr=c.getBoundingClientRect();let lx=ev.clientX-cr.left+14;if(lx+tip.offsetWidth>cr.width)lx-=tip.offsetWidth+28;tip.style.left=lx+"px";tip.style.top=(ev.clientY-cr.top+10)+"px"});
  hit.addEventListener("mouseleave",()=>{tip.style.display="none";cross.setAttribute("visibility","hidden")});
}

// Horizontal bar chart per test, value labels at bar ends.
function barChart(host,{title,desc,k,unit,d=1,color="--s1"}){
  host.innerHTML=`<h3>${title}</h3><p>${desc}</p>`;const T=D.tests.filter(t=>t[k]!=null), rowH=22, L=150, R=60, W=540, H=T.length*rowH+6;
  const svg=el("svg",{viewBox:`0 0 ${W} ${H}`},host), vmax=Math.max(...T.map(t=>t[k])), tip=tipEl(host);
  T.forEach((t,i)=>{const yy=i*rowH+3, w=Math.max(2,(W-L-R)*t[k]/vmax);
    const lb=el("text",{x:L-8,y:yy+rowH/2+1,"text-anchor":"end"},svg);lb.textContent=t.n+". "+t.test;
    el("rect",{x:L,y:yy+4,width:w,height:rowH-10,rx:3,fill:css(color)},svg);
    const v=el("text",{x:L+w+6,y:yy+rowH/2+1},svg);v.textContent=fmt(t[k],d)+" "+unit;
    const hit=el("rect",{x:0,y:yy,width:W,height:rowH,fill:"transparent"},svg);
    hit.addEventListener("mousemove",ev=>{tip.innerHTML=`<b>${t.n}. ${t.test}</b> (${t.result})<br>${title}: <b>${fmt(t[k],d)}</b> ${unit}<br>prompt ${t.p_n} tok, generated ${t.g_n} tok`;
      tip.style.display="block";const cr=host.getBoundingClientRect();tip.style.left=Math.min(ev.clientX-cr.left+14,cr.width-tip.offsetWidth-4)+"px";tip.style.top=(ev.clientY-cr.top+10)+"px"});
    hit.addEventListener("mouseleave",()=>tip.style.display="none")});
}

// Scatter: prompt speed vs prompt length (log x).
function ppScatter(host){
  host.innerHTML="<h3>Prompt reading speed vs prompt length</h3><p>Longer prompts are read faster per token: fixed overhead dominates short ones. Log scale.</p>";
  const T=D.tests.filter(t=>t.p_n>0), W=540, H=230, L=44, R=16, Tp=10, B=26, svg=el("svg",{viewBox:`0 0 ${W} ${H}`},host), tip=tipEl(host);
  const lx0=0, lx1=Math.ceil(Math.log10(Math.max(...T.map(t=>t.p_n)))), ymax=nice(Math.max(...T.map(t=>t.pp))*1.1);
  const x=v=>L+(W-L-R)*(Math.log10(v)-lx0)/(lx1-lx0), y=v=>Tp+(H-Tp-B)*(1-v/ymax);
  for(let i=0;i<=4;i++){const v=ymax*i/4;el("line",{x1:L,x2:W-R,y1:y(v),y2:y(v),stroke:i?css("--grid"):css("--axis")},svg);const tx=el("text",{x:L-6,y:y(v)+4,"text-anchor":"end"},svg);tx.textContent=v.toFixed(0)}
  for(let e=lx0;e<=lx1;e++){const tx=el("text",{x:x(10**e),y:H-8,"text-anchor":"middle"},svg);tx.textContent=(10**e).toLocaleString()+(e==lx1?" tokens":"")}
  T.forEach(t=>{const cx=x(t.p_n),cy=y(t.pp);el("circle",{cx,cy,r:5,fill:css("--s1"),stroke:css("--surface"),"stroke-width":2},svg);
    const lb=el("text",{x:cx+8,y:cy+4},svg);lb.textContent=t.n;
    const hit=el("circle",{cx,cy,r:12,fill:"transparent"},svg);
    hit.addEventListener("mousemove",ev=>{tip.innerHTML=`<b>${t.n}. ${t.test}</b><br>${t.p_n.toLocaleString()} prompt tokens<br><b>${fmt(t.pp,0)}</b> tokens/s, TTFT ${fmt(t.ttft,2)} s`;
      tip.style.display="block";const cr=host.getBoundingClientRect();tip.style.left=Math.min(ev.clientX-cr.left+14,cr.width-tip.offsetWidth-4)+"px";tip.style.top=(ev.clientY-cr.top+10)+"px"});
    hit.addEventListener("mouseleave",()=>tip.style.display="none")});
}

// Before vs after: grouped horizontal bars (baseline, this run) per test, plus a delta table.
function compare(host){
  if(!D.base||!D.base.length){host.remove();return}
  const B={};D.base.forEach(b=>B[b.n]=b);const T=D.tests.filter(t=>B[t.n]&&t.tg!=null);
  host.innerHTML=`<h2>Before vs after (baseline run ${D.baseName})</h2>`;
  const c=document.createElement("div");c.className="card";host.appendChild(c);
  const S=[{name:"Baseline "+D.baseName,c:"--s1"},{name:"This run",c:"--s2"}];
  c.innerHTML=`<h3>Generation speed per test</h3><p>Tokens per second while writing. Hover a row for exact values.</p><div class="legend">${S.map(s=>`<span><i style="background:${css(s.c)}"></i>${s.name}</span>`).join("")}</div>`;
  const rowH=34,L=170,R=70,W=1100,H=T.length*rowH+6,svg=el("svg",{viewBox:`0 0 ${W} ${H}`},c),tip=tipEl(c);
  const vmax=nice(Math.max(...T.map(t=>Math.max(t.tg,B[t.n].tg)))), x=v=>(W-L-R)*v/vmax;
  for(let i=0;i<=4;i++){const v=vmax*i/4;el("line",{x1:L+x(v),x2:L+x(v),y1:0,y2:H,stroke:i?css("--grid"):css("--axis")},svg)}
  T.forEach((t,i)=>{const b=B[t.n],yy=i*rowH+3;
    const lb=el("text",{x:L-8,y:yy+rowH/2+3,"text-anchor":"end"},svg);lb.textContent=t.n+". "+t.test;
    el("rect",{x:L,y:yy+3,width:Math.max(2,x(b.tg)),height:12,rx:3,fill:css("--s1")},svg);
    el("rect",{x:L,y:yy+17,width:Math.max(2,x(t.tg)),height:12,rx:3,fill:css("--s2")},svg);
    const d=(t.tg/b.tg-1)*100,v=el("text",{x:L+x(Math.max(t.tg,b.tg))+6,y:yy+rowH/2+3},svg);v.textContent=(d>=0?"+":"")+d.toFixed(0)+"%";
    const hit=el("rect",{x:0,y:yy,width:W,height:rowH,fill:"transparent"},svg);
    hit.addEventListener("mousemove",ev=>{tip.innerHTML=`<b>${t.n}. ${t.test}</b><br><i style="background:${css("--s1")}"></i>Baseline: <b>${fmt(b.tg)}</b> t/s (${b.result})<br><i style="background:${css("--s2")}"></i>This run: <b>${fmt(t.tg)}</b> t/s (${t.result})<br>Change: <b>${(d>=0?"+":"")+d.toFixed(1)}%</b>`;
      tip.style.display="block";const cr=c.getBoundingClientRect();tip.style.left=Math.min(ev.clientX-cr.left+14,cr.width-tip.offsetWidth-4)+"px";tip.style.top=(ev.clientY-cr.top+10)+"px"});
    hit.addEventListener("mouseleave",()=>tip.style.display="none")});
  const avg=(a,k)=>a.reduce((s,t)=>s+t[k],0)/a.length, bt=T.map(t=>B[t.n]);
  const pct=(a,b)=>((a/b-1)*100).toFixed(0)+"%";
  const tb=document.createElement("div");host.appendChild(tb);
  tb.innerHTML="<table><thead><tr><th>#</th><th>Test</th><th>Gen t/s before</th><th>Gen t/s after</th><th>Change</th><th>TTFT before</th><th>TTFT after</th><th>Result before / after</th></tr></thead><tbody>"+
    T.map(t=>{const b=B[t.n];return `<tr><td>${t.n}</td><td>${t.test}</td><td>${fmt(b.tg)}</td><td>${fmt(t.tg)}</td><td>${(t.tg>=b.tg?"+":"")+pct(t.tg,b.tg)}</td><td>${fmt(b.ttft,2)}</td><td>${fmt(t.ttft,2)}</td><td>${b.result} / ${t.result}</td></tr>`}).join("")+
    `<tr><td></td><td><b>Average</b></td><td><b>${fmt(avg(bt,"tg"))}</b></td><td><b>${fmt(avg(T,"tg"))}</b></td><td><b>+${pct(avg(T,"tg"),avg(bt,"tg"))}</b></td><td></td><td></td><td></td></tr></tbody></table>`;
}
compare(document.getElementById("cmp"));

const ts=document.getElementById("ts");
timeChart(ts,{title:"GPU and CPU utilization",desc:"GPU: share of time a kernel was running. Memory controller: how busy VRAM bandwidth is, the real limit while generating. CPU: all cores of the host.",unit:"%",max:100,
  series:[{k:"gpu_util",name:"GPU",c:"--s1"},{k:"gpu_mem_util",name:"GPU memory controller",c:"--s3"},{k:"cpu",name:"CPU (all cores)",c:"--s2"}]});
if(D.hasPower)timeChart(ts,{title:"GPU power draw",desc:"From nvidia-smi. Prompt reading draws the most; generation less.",unit:"W",
  series:[{k:"gpu_power_w",name:"GPU board power",c:"--s1"}]});
timeChart(ts,{title:"GPU memory in use",desc:`nvidia-smi memory.used, out of ${D.vram.toFixed(0)} GB.`,unit:"GB",max:D.vram,h:190,
  series:[{k:"gpu_mem_gb",name:"VRAM used",c:"--s1"}]});
const g2=document.createElement("div");g2.className="grid2";ts.appendChild(g2);
timeChart(g2,{title:"GPU temperature",desc:"Degrees C. A100s start slowing down in the high 80s.",unit:"°C",d:0,h:190,w:540,series:[{k:"gpu_temp_c",name:"Temperature",c:"--s2"}]});
timeChart(g2,{title:"GPU clocks",desc:"SM clock drops under a power or thermal limit.",unit:"MHz",d:0,h:190,w:540,series:[{k:"sm_clock_mhz",name:"SM clock",c:"--s1"},{k:"mem_clock_mhz",name:"Memory clock",c:"--s4"}]});
const g3=document.createElement("div");g3.className="grid2";ts.appendChild(g3);
timeChart(g3,{title:"Host memory used",desc:D.ram?`Out of ${D.ram.toFixed(0)} GB system RAM.`:"System RAM.",unit:"GB",max:D.ram||null,d:1,h:190,w:540,series:[{k:"mem_used_gb",name:"Used",c:"--s1"}]});
timeChart(g3,{title:"Swap used",desc:"Growth here means the host pushed memory to disk.",unit:"GB",d:2,h:190,w:540,series:[{k:"swap_gb",name:"Swap",c:"--s1"}]});
barChart(document.getElementById("ttft"),{title:"Time to first token",desc:"Seconds until the first streamed token. Dominated by prompt length.",k:"ttft",unit:"s",d:2});
barChart(document.getElementById("tg"),{title:"Generation speed",desc:"Tokens per second while writing the reply.",k:"tg",unit:"t/s"});
ppScatter(document.getElementById("pp"));
if(D.hasPower)barChart(document.getElementById("pw"),{title:"Average power per test",desc:"Mean total power during each test's window.",k:"avg_w",unit:"W"});
else document.getElementById("pw").remove();

document.getElementById("tbl").innerHTML="<table><thead><tr><th>#</th><th>Test</th><th>Result</th><th>TTFT s</th><th>Prompt tok</th><th>Prompt t/s</th><th>Gen tok</th><th>Gen t/s</th><th>Total s</th>"+(D.hasPower?"<th>Avg W</th><th>tok/J</th>":"")+"<th>Note</th></tr></thead><tbody>"+
  D.tests.map(t=>`<tr><td>${t.n}</td><td>${t.test}</td><td><span class="tag ${t.result}">${t.result}</span></td><td>${fmt(t.ttft,2)}</td><td>${t.p_n??"-"}</td><td>${fmt(t.pp,0)}</td><td>${t.g_n??"-"}</td><td>${fmt(t.tg)}</td><td>${fmt(t.total,2)}</td>`+
  (D.hasPower?`<td>${fmt(t.avg_w)}</td><td>${fmt(t.tok_per_j,2)}</td>`:"")+`<td>${(t.note||"").replace(/</g,"&lt;")}</td></tr>`).join("")+"</tbody></table>";
</script></body></html>
"""

if __name__ == "__main__":
    main()
