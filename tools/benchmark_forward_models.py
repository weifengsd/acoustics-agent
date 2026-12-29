"""Isolated, serial cross-model benchmarks with durable raw fields and reports.

Run from the repository root: python -m tools.benchmark_forward_models
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from html import escape
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter
import traceback

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "reports/forward_benchmark"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def worker(args):
    import numpy as np
    from pyacoustics.benchmarks.ocean import ocean_case, benchmark_controls
    from pyacoustics.forward import ForwardRequest
    from pyacoustics.models import create_forward_model
    out = Path(args.output)
    stem = f"{args.case}_{args.model}_{args.level}"
    controls = benchmark_controls(args.model, args.level, args.case)
    record = dict(case=args.case, model=args.model, level=args.level, controls=controls,
                  status="running", timings_s=[], repeat_max_abs_pressure_difference=0.,
                  source_sha256=source_hash())
    write_json(out / f"{stem}.json", record)
    try:
        scenario = ocean_case(args.case)
        previous = None
        for iteration in range(args.repeats):
            # Fresh models avoid crediting a cached field as a complete solve.
            start = perf_counter()
            result = create_forward_model(args.model, **controls).run(scenario, ForwardRequest.coherent_field())
            elapsed = perf_counter() - start
            record["timings_s"].append(elapsed)
            p = result.pressure
            if previous is not None:
                record["repeat_max_abs_pressure_difference"] = max(record["repeat_max_abs_pressure_difference"],
                    float(np.max(np.abs(p - previous))))
            previous = p.copy()
            np.savez_compressed(out / f"{stem}.npz", pressure=p,
                tl_db=result.transmission_loss_db, ranges_m=result.ranges_m,
                depths_m=result.receiver_depths_m, frequencies_hz=result.frequencies_hz,
                source_depths_m=result.source_depths_m)
            record.update(diagnostics=result.diagnostics, provenance=result.provenance,
                          shape=list(p.shape), finite_fraction=float(np.isfinite(p).mean()),
                          peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                              (1024**2 if sys.platform == "darwin" else 1024))
            write_json(out / f"{stem}.json", record)
        record["status"] = "ok"
    except Exception as error:
        from pyacoustics.forward import ForwardCapabilityError
        record.update(status="unsupported" if isinstance(error, ForwardCapabilityError) else "failed",
                      error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    write_json(out / f"{stem}.json", record)


def source_hash():
    digest = hashlib.sha256()
    for path in sorted((ROOT / "pyacoustics").rglob("*.py")) + [Path(__file__)]:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def metrics(a, b):
    import numpy as np
    delta = np.abs(a - b)
    return dict(median_abs_db=float(np.median(delta)), p95_abs_db=float(np.quantile(delta, .95)),
                rmse_db=float(np.sqrt(np.mean(delta**2))), max_abs_db=float(delta.max()))


def render(out, manifest):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pyacoustics.benchmarks.ocean import ocean_case
    from pyacoustics.models import MODEL_CATALOG
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    def load_records(pattern):
        values = [json.loads(path.read_text()) for path in sorted(out.glob(pattern))]
        return [r for r in values if r["case"] in manifest["cases"] and r["model"] in manifest["models"]]
    records = load_records("*_base.json")
    refinements = load_records("*_fine.json")
    colors = dict(bellhop="#0072B2", kraken="#222222", snap="#009E73", ramgeo="#D55E00",
                  oast="#CC79A7", snaprd="#56B4E9", prosim="#A57C00")
    convergence = []
    comparisons = []
    image_sections = []
    csv_rows = []
    for case in manifest["cases"]:
        scene = ocean_case(case)
        available = {r["model"]: r for r in records if r["case"] == case and r["status"] == "ok"}
        fields = {m: np.load(out / f"{case}_{m}_base.npz") for m in available}
        fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, constrained_layout=True)
        for di, (ax, depth) in enumerate(zip(axes, scene.run_grid.depths_m)):
            for m, data in fields.items():
                if m in {"snaprd", "prosim"}:
                    continue
                ax.plot(data["ranges_m"] / 1000, data["tl_db"][0, 0, di], color=colors[m],
                        label=m.upper(), linewidth=1.05, alpha=.85)
            ax.set_ylabel("TL (dB)")
            ax.set_title(f"Tx {scene.source.depths[0]:g} m | Rx {depth:g} m", loc="left")
            ax.grid(alpha=.2)
            ax.invert_yaxis()
        axes[0].legend(ncol=5)
        axes[-1].set_xlabel("Range (km)")
        fig.suptitle(f"{case} | {scene.frequency_hz:g} Hz | water depth {scene.environment.bottom.depth:g} m")
        fig.savefig(out / f"{case}_tl.png", dpi=160)
        fig.savefig(out / f"{case}_tl.svg")
        plt.close(fig)
        image_sections.append(f'<h2>{escape(case)} · 同深度 TL 曲线</h2><img src="{case}_tl.png" alt="{case} 同深度跨模型 TL 距离曲线">')
        if any(m in fields for m in ("snap", "snaprd", "prosim")):
            fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)
            for m in ("snap", "snaprd", "prosim"):
                if m in fields:
                    ax.plot(fields[m]["ranges_m"] / 1000, fields[m]["tl_db"][0, 0, 0],
                            label=m.upper(), color=colors[m], linestyle={"snap":"-", "snaprd":"--", "prosim":":"}[m])
            ax.invert_yaxis()
            ax.set(xlabel="Range (km)", ylabel="TL (dB)", title="Shared SNAP mode kernel: adapter consistency, not independent validation")
            ax.legend(); ax.grid(alpha=.2)
            fig.savefig(out / f"{case}_shared.png", dpi=150); plt.close(fig)
            image_sections.append(f'<details><summary>共享内核路径对照</summary><img src="{case}_shared.png" alt="共享内核曲线"></details>')
        for m, data in fields.items():
            for di, depth in enumerate(data["depths_m"]):
                for ri, distance in enumerate(data["ranges_m"]):
                    p = data["pressure"][0, 0, di, ri]
                    csv_rows.append([case, m, scene.frequency_hz, scene.source.depths[0], depth, distance,
                                     float(p.real), float(p.imag), float(data["tl_db"][0, 0, di, ri])])
                if "kraken" in fields and m != "kraken":
                    comparisons.append(dict(case=case, model=m, reference="kraken (comparison anchor, not oracle)",
                        depth_m=float(depth), **metrics(data["tl_db"][0, 0, di], fields["kraken"]["tl_db"][0, 0, di])))
            fine = next((r for r in refinements if r["case"] == case and r["model"] == m and r["status"] == "ok"), None)
            if fine:
                refined = np.load(out / f"{case}_{m}_fine.npz")
                difference = metrics(data["tl_db"], refined["tl_db"])
                convergence.append(dict(case=case, model=m, **difference,
                    screen_pass=difference["median_abs_db"] <= 1 and difference["p95_abs_db"] <= 3))
    with (out / "curves.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "model", "frequency_hz", "source_depth_m", "receiver_depth_m", "range_m", "pressure_real", "pressure_imag", "tl_db"])
        writer.writerows(csv_rows)
    write_json(out / "convergence.json", convergence)
    write_json(out / "comparisons.json", comparisons)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for ax, case in zip(axes, manifest["cases"]):
        selected = [r for r in records if r["case"] == case and r["status"] == "ok"]
        if selected:
            names = [r["model"] for r in selected]
            first = [r["timings_s"][0] for r in selected]
            warm = [np.median(r["timings_s"][1:] or r["timings_s"]) for r in selected]
            x = np.arange(len(names))
            ax.bar(x-.18, first, .36, label="First call (imports/JIT may apply)", color="#0072B2")
            ax.bar(x+.18, warm, .36, label="Warm fresh solve median", color="#D55E00")
            ax.set_xticks(x, names, rotation=35)
            ax.set_yscale("log")
        ax.set(title=case, ylabel="Wall time (s, log scale)")
        ax.legend(fontsize=7)
    fig.savefig(out / "performance.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
    for ax, case in zip(axes, manifest["cases"]):
        s = ocean_case(case)
        ax.plot([p.c for p in s.environment.ssp.data], [p.depth for p in s.environment.ssp.data], color="#0072B2")
        for depth in s.run_grid.depths_m:
            ax.axhline(depth, color="#D55E00", alpha=.5, linestyle="--")
        ax.invert_yaxis(); ax.grid(alpha=.2)
        ax.set(title=case, xlabel="Sound speed (m/s)", ylabel="Depth (m)")
    fig.savefig(out / "environments.png", dpi=150); plt.close(fig)
    def table(headers, rows):
        return '<div class="table-wrap"><table><thead><tr>'+''.join(f'<th>{escape(str(h))}</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{escape(str(v))}</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
    execution = table(["环境", "模型", "状态", "首次 s", "温态中位 s", "温态范围 s", "进程峰值 MiB", "说明"], [
        [r["case"], r["model"], r["status"], f'{r["timings_s"][0]:.3f}' if r["timings_s"] else "-",
         f'{np.median(r["timings_s"][1:]):.3f}' if len(r["timings_s"]) > 1 else "-",
         f'{min(r["timings_s"][1:]):.3f}–{max(r["timings_s"][1:]):.3f}' if len(r["timings_s"]) > 1 else "-",
         f'{r.get("peak_rss_mib", 0):.1f}', r.get("error", r.get("diagnostics", {}).get("backend", ""))] for r in records])
    refine_table = table(["环境", "模型", "TL 中位绝对差 dB", "P95 dB", "最大差 dB", "加密筛查"], [
        [r["case"], r["model"], f'{r["median_abs_db"]:.3f}', f'{r["p95_abs_db"]:.3f}', f'{r["max_abs_db"]:.3f}',
         "通过" if r["screen_pass"] else "需继续加密"] for r in convergence])
    compare_table = table(["环境", "模型 vs Kraken", "Rx m", "中位绝对差 dB", "P95 dB"], [
        [r["case"], r["model"], r["depth_m"], f'{r["median_abs_db"]:.3f}', f'{r["p95_abs_db"]:.3f}'] for r in comparisons])
    catalog = table(["模型", "家族", "当前计算内核", "公共场景/输出边界"], [[m, *v] for m, v in MODEL_CATALOG.items()])
    failed_refine = [f'{r["case"]}/{r["model"]}: {r["status"]} {r.get("error", "")}' for r in refinements if r["status"] != "ok"]
    findings = []
    for case in manifest["cases"]:
        conv = [r for r in convergence if r["case"] == case]
        passed = [r["model"] for r in conv if r["screen_pass"]]
        failed = [r["model"] for r in conv if not r["screen_pass"]]
        findings.append(f'{case}：加密筛查通过 {", ".join(passed) or "无"}；需继续加密 {", ".join(failed) or "无"}。')
    findings.append('未通过加密的模型当前耗时不用于同精度优劣排序；共享 SNAP 内核的三条路径不能当作三份独立正确性证据。')
    provenance_ok = all(r.get("source_sha256") == manifest["source_sha256"] for r in records + refinements)
    write_json(out / "summary.json", dict(findings=findings, source_consistent=provenance_ok,
        successful_base_runs=sum(r["status"] == "ok" for r in records), planned_base_runs=len(records),
        convergence_passes=sum(r["screen_pass"] for r in convergence), convergence_checks=len(convergence)))
    findings_html = '<ul>'+''.join(f'<li>{escape(v)}</li>' for v in findings)+'</ul>'
    if not provenance_ok:
        findings_html += '<p class="note">源码摘要不一致：本目录混入了旧运行结果，需要重新运行受影响项目。</p>'
    html = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Acoustics Agent 正演模型 benchmark</title>
<style>body{{margin:0;background:#f7f9fa;color:#20282c;font:15px/1.7 system-ui,sans-serif}}main{{max-width:1180px;margin:auto;padding:32px 24px 72px}}h1{{font-size:30px}}h2{{font-size:22px;margin-top:36px;border-bottom:1px solid #cbd4d8;padding-bottom:8px}}img{{display:block;max-width:100%;height:auto;margin:18px auto}}.note{{border-left:4px solid #c26512;padding:12px 18px;background:#fff4e6}}.table-wrap{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:13px;background:white}}th,td{{text-align:left;border:1px solid #d3dcdf;padding:8px;vertical-align:top}}th{{background:#e5edef}}a{{color:#006999}}code{{overflow-wrap:anywhere}}details{{margin:16px 0}}@media(max-width:600px){{main{{padding:18px 12px}}h1{{font-size:25px}}}}</style></head><body><main>
<h1>Acoustics Agent · 正演模型与性能评估</h1><p>{manifest["created_utc"]} · 源码基线 <code>{manifest["git_head"][:12]}</code> + 本次工作树修改 · <a href="../../docs/development/model_inventory.md">模型审计与资料索引</a> · <a href="../../docs/api/model_parameters.md">参数接口规范</a></p>
<p class="note">本报告采用同一物理环境、源深和接收网格进行实测。跨模型差值不等于原版 oracle 误差；共享 SNAP 内核的路径不计作独立验证。未通过离散加密检查的曲线保留为诊断结果，性能数值仅代表当前精度设置。</p>
<h2>本轮结论</h2>{findings_html}
<h2>实验条件</h2><p>Munk：水深 4000 m，50 Hz，Tx 100 m，Rx 100/1000/1300 m，距离 1–100 km、步长 500 m。c(z)=1500[1+0.00737(η−1+exp(−η))]，η=2(z−1300)/1300；81 个深度节点使用 c-linear 插值。Pekeris 控制组：水深 200 m、等声速 1500 m/s、100 Hz、Tx 50 m、Rx 50/100/150 m，距离 0.5–20 km、步长 100 m。两组均为平坦压力释放表面、无损水体（密度 1 g/cm³），流体底半空间 cp=1800 m/s、ρ=1.8 g/cm³、α=0.5 dB/波长，无剪切、粗糙度或额外水体吸收。</p>
<p>50 Hz 用于可复现的深海初筛；射线近似在低频和焦散附近可能不适用。本轮没有代替 1 kHz 生产工况验收。不同求解器按自身离散方法近似同一连续 SSP，输入节点一致不代表网格误差相同。</p><img src="environments.png" alt="声速剖面和接收深度">
{''.join(image_sections)}
<h2>性能实测</h2><p>各模型串行运行于独立子进程，BLAS/OMP/Numba 线程限制为 1；首次计时含按需导入和可能的 JIT，随后两次新建模型完整求解，排除复用已计算声场的缓存收益。进程峰值内存包含 Python、库、JIT 与返回数组，不能解释为纯求解器内存。外层进程启动、报告绘图和磁盘输出不计入 solve 时间。首次调用可能命中磁盘 JIT 缓存，故不称为无缓存冷启动。</p>{execution}<img src="performance.png" alt="首次调用与温态计算性能">
<h2>离散加密检查</h2><p>Bellhop 同时加倍声束并减半射线步长；Kraken/SNAP 家族减半深度步长，SNAP 扫描密度加倍；RAMGeo 减半距离/深度步长并增加底部缓冲区；OAST 积分样本加倍。相同采样点的 TL 中位绝对差 ≤1 dB 且 P95 ≤3 dB 为本轮预设筛查阈值，并非全域收敛证明。深海相干条纹对相位非常敏感，未通过者需继续分项细化。</p>{refine_table}<p>{escape('; '.join(failed_refine))}</p>
<h2>跨模型差值</h2><p>以 Kraken 为比较锚点，逐接收深度统计未经平滑、无幅值拟合的点对点 TL 差。该锚点也必须接受收敛检查；不据此判定哪个模型准确。相位 convention 尚按各原生模型保留，本轮不计算跨模型复声压 RMSE。</p>{compare_table}
<h2>模型覆盖与改进方向</h2>{catalog}<p>优先修复公共场景中的数值不稳定和未收敛设置；随后补齐 OAST 梯度剖面的无损映射，ORCA/GAMA 的独立场景编译器及原版场 oracle。PROSIM 的独立复平面控制器、复杂弹性介质、强距离相关场景和 Field3D native 仍需单独验收。OASR/POPP/TPEM 应分别使用反射系数、混响时间响应和电磁场 benchmark。</p>
<h2>复现与原始证据</h2><p><code>python -m tools.benchmark_forward_models --repeats 3 --timeout 120</code>。已有结果可用 <code>--render-only</code> 重建报告。</p><p><a href="manifest.json">运行清单与软件版本</a> · <a href="scenarios.json">完整场景参数</a> · <a href="curves.csv">全部复声压与 TL 曲线 CSV</a> · <a href="convergence.json">加密指标</a> · <a href="comparisons.json">逐深度差值</a>。每次模型运行另存 JSON、NPZ 和日志；超时/失败不会伪装成通过。</p>
<p>机器：{escape(manifest["platform"])}；Python {escape(manifest["python"])}。源文件摘要：<code>{manifest["source_sha256"]}</code>。性能属于这台机器上的局部结果，不外推为生产吞吐量。</p></main></body></html>'''
    (out / "index.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--models", nargs="+", default=["bellhop", "kraken", "snap", "snaprd", "prosim", "ramgeo", "oast"])
    parser.add_argument("--cases", nargs="+", default=["munk50", "pekeris100"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model"); parser.add_argument("--case")
    parser.add_argument("--level", choices=["base", "fine"], default="base")
    args = parser.parse_args()
    out = Path(args.output).resolve(); out.mkdir(parents=True, exist_ok=True)
    if args.repeats < 1 or args.timeout <= 0:
        parser.error("repeats and timeout must be positive")
    if args.worker:
        worker(args); return
    if args.render_only:
        render(out, json.loads((out / "manifest.json").read_text())); return
    from importlib.metadata import version
    from pyacoustics.benchmarks.ocean import scene_record
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), cases=args.cases, models=args.models,
        repeats=args.repeats, per_worker_timeout_s=args.timeout, platform=platform.platform(),
        python=sys.version, processor=platform.processor(), logical_cpus=os.cpu_count(),
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        source_sha256=source_hash(), versions={p: version(p) for p in ("numpy", "scipy", "numba", "matplotlib")},
        thread_limits={k:"1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")})
    write_json(out / "manifest.json", manifest)
    write_json(out / "scenarios.json", {c: scene_record(c) for c in args.cases})
    env = dict(os.environ, **manifest["thread_limits"], MPLBACKEND="Agg")
    for case in args.cases:
        for model in args.models:
            for level in ("base", "fine"):
                stem = f"{case}_{model}_{level}"
                cmd = [sys.executable, "-m", "tools.benchmark_forward_models", "--worker", "--model", model,
                       "--case", case, "--level", level, "--output", str(out), "--repeats", str(args.repeats if level == "base" else 1)]
                print(f"Running {stem}", flush=True)
                start = perf_counter()
                with (out / f"{stem}.log").open("w") as log:
                    try:
                        completed = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=log, timeout=args.timeout)
                        failure = "failed" if completed.returncode else None
                    except subprocess.TimeoutExpired:
                        failure = "timeout"
                path = out / f"{stem}.json"
                record = json.loads(path.read_text()) if path.exists() else dict(case=case, model=model, level=level, timings_s=[])
                if failure:
                    record.update(status=failure, error=f"worker {failure}; see {stem}.log")
                record["worker_wall_s"] = perf_counter() - start
                write_json(path, record)
                print(f"  {record['status']} ({record['worker_wall_s']:.2f}s)", flush=True)
                if level == "base" and record["status"] != "ok":
                    break
    render(out, manifest)
    print(out / "index.html", flush=True)


if __name__ == "__main__":
    main()
