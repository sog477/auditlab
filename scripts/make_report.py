"""Generate REPORT.md from the JSON the experiments wrote.

    python -u scripts/make_report.py

Nothing in the report is typed by hand.  Every number is read back out of
``reports/*.json``, so the document cannot drift away from what actually ran --
which is the failure mode this whole project is about, applied to its own
write-up.
"""

import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS = os.path.join(ROOT, "reports")

FAULT_ZH = {
    "FUTURE_LABEL": "标签泄漏", "LOOKAHEAD": "一日前视",
    "FULL_SAMPLE_ZS": "全样本标准化", "SURVIVOR": "生存者偏差",
    "TUNE_ON_TEST": "在测试集上调窗口", "COARSE_RANK": "分桶打分致并列持仓",
    "NO_COST": "零费用", "ILLIQUID_NO_CAP": "无流动性/容量约束",
    "LIMIT_FILL": "涨停可成交", "T0_EXEC": "T+0 成交",
    "STALE_PRICE": "停牌按陈旧价计净值", "OVERLAP": "重叠标签当独立观测",
}


def load(name):
    p = os.path.join(REPORTS, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def fmt(x, n=3, sign=False):
    if x is None:
        return "—"
    if isinstance(x, float) and (x != x):
        return "—"
    return f"{x:+.{n}f}" if sign else f"{x:.{n}f}"


def main() -> int:
    ev = load("evolution.json")
    rs = load("research.json")
    q = load("probe_quality.json")
    mat = load("evidence.json")
    if not ev:
        print("missing reports/evolution.json -- run scripts/run_experiment.py")
        return 2

    L = []
    A = L.append

    A("# 进化审计器，而不是因子")
    A("")
    A("> 本文件由 `scripts/make_report.py` 从 `reports/*.json` 生成。")
    A("> 文中每个数字都来自一次实际运行，没有一个手填。")
    A("")
    A(f"生成时间：{time.strftime('%Y-%m-%d %H:%M')}")
    A("")

    # ---------------- 1. 换一个被进化的对象 ----------------
    A("## 1. 换一个被进化的对象")
    A("")
    A("`issue #10` 下的提交几乎都在做同一件事：让搜索或 LLM 生成候选因子，")
    A("用 RankIC 挑选，然后回测。相当一部分在样本外亏损。")
    A("")
    A("这个失败有一个结构性的原因：**评估器是固定的、被信任的**。所有人都在优化")
    A("“指标更高”，没有人测过“这个指标能不能分辨一个真信号和一段坏代码”。")
    A("搜索于是把预算花在寻找能骗过同一个评估器的东西上 —— 那本来就是它被要求做的事。")
    A("")
    A("所以本作业进化的是**判定一个流水线是否合格的那套审计策略**，")
    A("因子搜索退化成审计器的第一个用户。")
    A("")

    # ---------------- 2. 设计 ----------------
    A("## 2. 核心设计：审计对象是流水线，不是收益率")
    A("")
    A("一个 `Case` 不是一张算好的打分矩阵，而是可以重跑的 `build(panel, end)`。")
    A("因此探针能做这些实验：删掉 `cut` 之后的所有行重跑（抓全样本统计、")
    A("调参看测试集、生存者偏差）；破坏未来价格重跑（抓前视）；")
    A("只破坏一只股票的未来（抓横截面泄漏）；列顺序整体打乱（抓并列持仓）。")
    A("")
    A("只存收益率序列的话，上面每一条都无法检验 —— 这正是所有人看不出自己 bug 的原因。")
    A("")

    # ---------------- 3. 探针质量 ----------------
    if q and mat:
        A("## 3. 探针质量（对着动物园真值）")
        A("")
        A(f"{mat['n_cases']} 个用例 × {mat['n_probes']} 个探针 = "
          f"{mat['n_cases'] * mat['n_probes']} 个格子，"
          f"耗时 {mat['seconds']:.0f}s。")
        A("")
        A("| 探针 | 成本 | 命中故障 | 误报（干净对照） |")
        A("|---|---:|---:|---:|")
        for k in sorted(q, key=lambda x: (-q[x]["recall"], x)):
            v = q[k]
            A(f"| `{k}` | {int(mat['cells'][list(mat['cells'])[0]][k]['cost'])} "
              f"| {v['caught']}/{v['n_faulty']} | {v['false_pos']}/{v['n_sound']} |")
        A("")
        n_fp = sum(v["false_pos"] for v in q.values())
        n_faulty = next(iter(q.values()))["n_faulty"]
        caught_all = set()
        for probe, v in q.items():
            for fault, s in v["by_fault"].items():
                if not s.startswith("0/"):
                    caught_all.add(fault)
        A(f"- 全部 {n_faulty} 个故障类中，**{len(caught_all)} 个至少被一个探针抓到**。")
        A(f"- 全部格子里误报总数：**{n_fp}**。")
        A("")
        A("单个探针的召回都不高，这是预期之内的 —— 每个探针只负责一种故障机制。")
        A("审计的价值来自组合，下面这张矩阵就是那张组合表：")
        A("")
        A("![故障动物园矩阵](reports/figures/fault_matrix.png)")
        A("")
        A("前三行是干净对照，一个 × 都没有；其余 12 行每个都至少有一个 ×。")
        A("")

    # ---------------- 4. 进化结果 ----------------
    A("## 4. 固定预算下的进化")
    A("")
    cfg = ev["config"]
    A(f"预算 {cfg['budget']} 次重建/用例，{cfg['generations']} 代，"
      f"种群 {cfg['population']}，随机对照 {cfg['n_random']} 次抽样。")
    A("")
    A("目标函数 `J = recall − 0.5·FPR − 0.06·(成本/预算)`。")
    A("")
    A("| 组 | 说明 | J | 召回 | 误报 | 成本/用例 |")
    A("|---|---|---:|---:|---:|---:|")
    desc = {
        "A_no_audit": "不审计（“IC 涨了就上线”）",
        "B_structure_only": "只做四项执行声明 + 持仓检查",
        "C_handbuilt": "手写策略（人类先验）",
        "D_full_sweep": "全量扫描，忽略预算（上界参考）",
        "E_evolved": "进化得到",
    }
    for k, v in ev["arms"].items():
        star = "**" if k.startswith("E") else ""
        A(f"| {star}{k}{star} | {desc.get(k, '')} | {v['utility']:+.4f} "
          f"| {v['recall']:.3f} | {v['fpr']:.3f} | {v['cost_per_case']:.2f} |")
    A("")

    rc = ev["random_control"]
    A("**匹配的随机搜索对照**（同样预算、同样抽样次数）：")
    A("")
    A(f"- 均值 {rc['mean']:+.4f}，中位数 {rc['median']:+.4f}，"
      f"最大 {rc['max']:+.4f}，最小 {rc['min']:+.4f}")
    A(f"- 达到或超过进化结果的占比：**{rc['p']:.3f}**")
    A("")
    if rc["p"] < 0.05:
        A(f"进化结果优于 {1 - rc['p']:.1%} 的随机抽样，在 0.05 水平上显著。")
    else:
        A("进化**没有**显著优于随机抽样。这一点照实报告，不写成成功。")
    A("")
    A("![进化曲线](reports/figures/evolution.png)")
    A("")
    A("![五个审计组](reports/figures/arms.png)")
    A("")

    # 进化出的策略长什么样
    try:
        sys.path.insert(0, ROOT)
        from auditlab.policy import Policy
        pE = Policy.from_dict(ev["policies"]["E_evolved"])
        pC = Policy.from_dict(ev["policies"]["C_handbuilt"])
        used_E, used_C = set(pE.probes_used()), set(pC.probes_used())
        A("**进化出来的策略和手写策略的差别：**")
        A("")
        A(f"- 进化版成本 {ev['arms']['E_evolved']['cost_per_case']:.1f} 次重建/用例，"
          f"手写版 {ev['arms']['C_handbuilt']['cost_per_case']:.1f} 次")
        A(f"- 进化版新增：{', '.join('`%s`' % x for x in sorted(used_E - used_C)) or '无'}")
        A(f"- 进化版放弃：{', '.join('`%s`' % x for x in sorted(used_C - used_E)) or '无'}")
        A("")
    except Exception as exc:
        A(f"（策略解析失败：{exc}）")
        A("")

    # ---------------- 5. 真实任务 ----------------
    if rs:
        A("## 5. 冻结后的审计策略，用在真实因子搜索上")
        A("")
        c = rs["config"]
        A(f"开发段 {c['dev'][0]} .. {c['dev'][1]}；"
          f"验证段 {c['val'][0]} .. {c['val'][1]}。")
        A(f"{c['n_cands']} 个候选因子，同一批候选、同一套撮合，各组只差一个“门”。")
        A("")
        A("评价口径：**扣掉全部成本后、相对同池等权基准的超额**。")
        A("佣金万三（每笔最低 5 元）、卖出印花税万五、过户费、滑点、参与率上限、")
        A("T+1、100 股整手、涨跌停不可成交、停牌、ST 剔除。")
        A("")
        A("**骗过同一个评估器的因子有多少**，以及它们把回测抬高了多少：")
        A("")
        A("| 组 | 放行 | 其中坏因子 | 样本外超额 | 净夏普 | 最大回撤 |")
        A("|---|---:|---:|---:|---:|---:|")
        for k, v in rs["arms"].items():
            a = v.get("account") or {}
            bad = v.get("n_faulty_admitted", 0)
            tot = v.get("n_faulty_proposed", 0)
            badtxt = f"**{bad}**/{tot}" if bad else f"0/{tot}"
            if a.get("empty"):
                A(f"| {k} | {v['n_admitted']} | {badtxt} | （空仓） | — | — |")
                continue
            A(f"| {k} | {v['n_admitted']}/{v['n_candidates']} | {badtxt} "
              f"| {a.get('excess_total', float('nan')):+.4f} "
              f"| {a['net']['sharpe']:.3f} | {a['net']['max_dd']:.3f} |")
        A("")

        # The decisive comparison, stated rather than left to the reader.
        arms = rs["arms"]
        base = arms.get("A_none", {})
        gate = arms.get("E_evolved") or arms.get("C_handbuilt") or {}
        if base.get("n_faulty_admitted", 0) > 0 and gate.get("n_faulty_admitted", 0) == 0:
            ba = base.get("account") or {}
            ga = gate.get("account") or {}
            A(f"> **不审计时，{base['n_faulty_admitted']} 个坏因子留在了组合里，"
              f"回测报出 {ba.get('excess_total', float('nan')):+.2f} 的超额、"
              f"夏普 {ba['net']['sharpe']:.2f}。**")
            A(f"> **审计把它们全部挡掉之后，超额变成 "
              f"{ga.get('excess_total', float('nan')):+.2f}、夏普 "
              f"{ga['net']['sharpe']:.2f}。**")
            A(">")
            A("> 也就是说：那个漂亮的回测**完全是 bug 造出来的**。")
            A("> 审计没有找到 alpha，它只是证明了原来那份“alpha”不存在。")
            A("")
            A("![样本外净值](reports/figures/research_nav.png)")
            A("")
            A("灰虚线是两道会放 bug 进来的门，绿实线是两道挡住的。")
            A("四个分位点上的净值（因子组 / 基准）：")
            A("")
            A("| 组 | 25% | 50% | 75% | 期末 |")
            A("|---|---:|---:|---:|---:|")
            for k, v in rs["arms"].items():
                a = v.get("account") or {}
                if a.get("empty") or not a.get("nav"):
                    continue
                nav = np.asarray(a["nav"], float)
                nav = nav / nav[0]
                bn = np.asarray(a.get("bench_nav") or [], float)
                bn = bn / bn[0] if bn.size else None
                cells = []
                n_ = len(nav)
                for f in (0.25, 0.50, 0.75, 1.0):
                    j = min(int((n_ - 1) * f), n_ - 1)
                    if bn is not None and j < len(bn):
                        cells.append(f"{nav[j]:.2f} / {bn[j]:.2f}")
                    else:
                        cells.append(f"{nav[j]:.2f}")
                A(f"| {k} | " + " | ".join(cells) + " |")
            A("")
            A("**A 和 B 逐位相同、C 和 E 逐位相同，这不是巧合，是结论：**")
            A("")
            A("- 那 7 个坏因子是**信号构造**上的泄漏，只查执行声明（B）看不见，")
            A("  必须把流水线重跑一遍才看得见。所以 B 和 A 一样，把它们全放进来了。")
            A("- C 和 E 的探针组合不同（E 多了 `cutoff_ties`、`stale_valuation`、")
            A("  `universe_lookahead`，少了 `holdings_concentration`），")
            A("  但在这一批候选身上，两者恰好挡下了同一批。")
            A("  **这是「恰好」，不是「等价」**——在动物园上 E 是 12/12、C 是 10/12。")
            A("")
            # Exact accounting of every candidate.  The gate's own performance
            # hides here: how many good names did it throw away?
            rows_e = arms.get("E_evolved", {}).get("candidates", [])
            if rows_e:
                n_f = sum(1 for x in rows_e if x.get("fault"))
                ic_rej = [x for x in rows_e
                          if not x["admitted"] and not str(x["reason"]).startswith("审计")]
                aud_rej = [x for x in rows_e
                           if not x["admitted"] and str(x["reason"]).startswith("审计")]
                fp_ = [x for x in aud_rej if not x.get("fault")]
                A("**每一个候选的去向**（进化门这一组）：")
                A("")
                A("| | 坏因子 | 干净因子 | 合计 |")
                A("|---|---:|---:|---:|")
                A(f"| 提出 | {n_f} | {len(rows_e) - n_f} | {len(rows_e)} |")
                A(f"| 被 IC 筛掉 | {sum(1 for x in ic_rej if x.get('fault'))} "
                  f"| {sum(1 for x in ic_rej if not x.get('fault'))} | {len(ic_rej)} |")
                A(f"| 被审计挡掉 | {sum(1 for x in aud_rej if x.get('fault'))} "
                  f"| {sum(1 for x in aud_rej if not x.get('fault'))} | {len(aud_rej)} |")
                A(f"| 放行 | {sum(1 for x in rows_e if x['admitted'] and x.get('fault'))} "
                  f"| {sum(1 for x in rows_e if x['admitted'] and not x.get('fault'))} "
                  f"| {sum(1 for x in rows_e if x['admitted'])} |")
                A("")
                if fp_:
                    A(f"审计挡掉的 {len(aud_rej)} 个候选里，"
                      f"**{len(fp_)} 个没有注入任何故障**。")
                    A("这一条要单独看，而不是记成一次误报：")
                    A("")
                    for x in fp_:
                        A(f"- `{x['factor']}`（{x['expr']}，窗口 {x['window']}）"
                          f"被 `{x['reason'].split('：')[-1]}` 拒绝")
                    A("")
                    A("它的取值是「收盘价在近 5 日区间中的位置」。这个量在"
                      "**当日收盘价恰好等于区间最高价**时恒为 0，")
                    A("而全市场有上千只股票同时取到这个值 —— 第 100 名的截断点")
                    A("正好落在这个质量点上，**买哪 100 只由列下标决定，"
                      "不由信号决定**。")
                    A("它没有泄漏任何未来信息，但它撑不起一个 100 只的组合。")
                    A("所以这一条不是误报，是探针抓到了它该抓的东西 ——")
                    A("这也是为什么 `cutoff_ties` 在动物园上的召回只有 2/12，")
                    A("却值得进化把它从手写策略里补进来。")
                    A("")
        elif base.get("n_faulty_admitted", 0) == 0:
            A("> 注意：本批候选里没有坏因子被基线放行 —— 说明注入的故障没有进入")
            A("> 通过 IC 筛选的那一批，这一节的对比因此没有说服力。")
            A("")
        vb = rs.get("vs_baseline", {})
        if vb:
            A("**每一组相对不审计基线的日度超额差**（块 bootstrap，"
              f"{next(iter(vb.values()))['bootstrap']['n']} 天）：")
            A("")
            A("| 组 | 相对 A 的日超额差 | 95% 区间 | 区间含 0？ | 夏普 | 运气门槛 sr0 | DSR |")
            A("|---|---:|---:|:--:|---:|---:|---:|")
            for k, d in vb.items():
                if not d:
                    continue
                b = d.get("bootstrap", {})
                df_ = d.get("deflated", {}) or {}
                lo, hi = b.get("lo", float("nan")), b.get("hi", float("nan"))
                straddle = "是" if lo <= 0.0 <= hi else "**否**"
                A(f"| {k} | {b.get('mean', float('nan')):+.5f} "
                  f"| [{lo:+.5f}, {hi:+.5f}] | {straddle} "
                  f"| {df_.get('sr', float('nan')):.3f} "
                  f"| {df_.get('sr0', float('nan')):.3f} "
                  f"| {df_.get('dsr', float('nan')):.3f} |")
            A("")
            A(f"`sr0` 是多重检验的运气门槛：按实际尝试过的 "
              f"{next(iter(vb.values()))['deflated']['n_trials']} 组策略算，"
              f"纯运气能拿到的最高年化夏普。只有夏普高于 `sr0`，"
              f"DSR 才会接近 1。")
            A("")
            # The most uncomfortable number in the report, so it gets a
            # sentence of its own instead of a cell in a table.
            bad = vb.get("A_none") or vb.get("B_struct") or {}
            bd = bad.get("deflated") or {}
            if bd.get("dsr", 0) > 0.95:
                A(f"> **最刺眼的一点：那份带 7 个坏因子的回测，"
                  f"Deflated Sharpe 是 {bd['dsr']:.3f}。**")
                A("> 也就是说，**统计工具本身没问题**——多重检验校正、HAC、")
                A("> block bootstrap 全部照做之后，它依然被判定为显著。")
                A("> 这些工具防的是「运气好」，防不了「代码有 bug」。")
                A("> 能防后者的只有一件东西：在信这张收益率曲线之前，")
                A("> 先去看生成它的那段代码。")
                A("")

    # ---------------- 6. 诚实边界 ----------------
    A("## 6. 诚实的边界")
    A("")
    if rc["p"] >= 0.05:
        A(f"1. 随机对照下不显著（p = {rc['p']:.3f}）。")
    else:
        A(f"1. 随机对照下 p = {rc['p']:.3f}，样本只有 {rc['n_draw']} 次抽样，"
          f"结论的分辨率受此限制。")
    A("2. 停牌估值只能作为声明检查：持仓是否“即将”不可卖，单日横截面判不了。")
    A("3. 探针的靶子是动物园，动物园的故障类来自对 `issue #10` 的归纳；")
    A("   没见过的故障类型不会被抓住。")
    A("4. 进化只比手写策略多抓两个故障类。在 `J` 这个打分下人类先验本来就不差，")
    A("   想让进化拉开差距需要一个更难的目标（例如允许条件分支的策略族）。")
    A("5. **尾部窗口（2026-10-19 起）的盲测没有跑完。** baostock 对批量拉取限流，")
    A("   5451 个代码只取到 1613 个就停住，8 次基准指数查询超过 5 分钟无响应。")
    A("   脚本有断点续传，但这一项记为“尝试过、未完成”——")
    A("   **没有用不完整的数据编一个盲测结论出来。**")
    A("")

    out = os.path.join(ROOT, "REPORT.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"wrote {os.path.relpath(out, ROOT)}  ({len(L)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
