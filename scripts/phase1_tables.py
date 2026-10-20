"""Markdown tables for docs/phase1-latency.md from reports/phase1/*.json."""
import json
import statistics
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "reports" / "phase1"
runs = {n: json.load(open(R / f"{n}.json")) for n in ("A_remote", "A_local", "B_ollama_remote", "B_ollama_local")}
names = {"A_remote": "A: наш сервер, voyager → сервер", "A_local": "A: наш сервер, локально на сервере",
         "B_ollama_remote": "B: Ollama Q8_0, voyager → сервер", "B_ollama_local": "B: Ollama Q8_0, локально на сервере"}
print("| Путь | Вход | n | p50 | p95 | p99 | max |\n|---|---|---|---|---|---|---|")
for k, d in runs.items():
    for inp, label in (("R", "R реальные"), ("S", "S синтетика 2K")):
        s = d[inp]
        print(f"| {names[k]} | {label} | {s['n']} | {s['p50']:.3f} | {s['p95']:.3f} | {s['p99']:.3f} | {s['max']:.3f} |")
print("\nПервые 20 запросов R после старта/прогрева, и пачки по 5 одновременных (max в пачке, 20 пачек):\n")
print("| Путь | первые 20: p50 | первые 20: max | остальные R: p50 | остальные R: max | пачка×5: p50(max) | пачка×5: p95(max) | пачка×5: max |\n|---|---|---|---|---|---|---|---|")
for k, d in runs.items():
    f, r, b = d["R"]["first20"], d["R"]["rest"], d["burst"]
    print(f"| {names[k]} | {f['p50']:.3f} | {f['max']:.3f} | {r['p50']:.3f} | {r['max']:.3f} | {b['p50']:.3f} | {b['p95']:.3f} | {b['max']:.3f} |")
print("\nloadavg клиента (1/5/15 мин) до → после:")
for k, d in runs.items():
    c = d.get("client_loadavg")
    print(f"- {names[k]} ({c['host']}): {c['before']} → {c['after']}" if c else f"- {names[k]}: не записан (клиент — сам сервер, бот-нагрузки нет)")
tok = sorted(runs["A_local"]["R"]["tokens"])
q = lambda p: tok[int(round(p * (len(tok) - 1)))]
print(f"\nДлина промпта R (токены, из usage): min {tok[0]}, p50 {q(.5)}, p95 {q(.95)}, max {tok[-1]}; S: {runs['A_local']['S']['tokens']}")
btok = sorted(runs["B_ollama_local"]["R"]["tokens"]); print(f"Ollama usage.input_tokens R: min {btok[0]}, p50 {btok[len(btok)//2]}, max {btok[-1]}; совпадает с нашим поэлементно: {runs['A_local']['R']['tokens'] == runs['B_ollama_local']['R']['tokens']}")
a, b = runs["A_remote"]["R"]["noul"], runs["B_ollama_remote"]["R"]["noul"]
d = [abs(x - y) for x, y in zip(a, b)]
mean_a, mean_b = statistics.fmean(a), statistics.fmean(b)
corr = statistics.correlation(a, b)
print(f"\nA vs B на R (n={len(a)}, debug): mean|Δnoul| {statistics.fmean(d):.4f}, median {statistics.median(d):.4f}, max {max(d):.4f}, corr {corr:.4f}; "
      f"mean noul A {mean_a:.4f} B {mean_b:.4f}; A−B mean {statistics.fmean([x - y for x, y in zip(a, b)]):+.4f}")
print(f"A noul min/max {min(a):.3f}/{max(a):.3f}; B {min(b):.3f}/{max(b):.3f}; S: A {runs['A_remote']['S']['noul']:.4f} B {runs['B_ollama_remote']['S']['noul']:.4f}")
