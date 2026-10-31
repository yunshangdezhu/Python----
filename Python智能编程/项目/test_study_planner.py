# -*- coding: utf-8 -*-
"""
study_planner 的单元测试

============================
测试目标
============================
覆盖课程项目要求中点名的测试场景：
1. 空任务列表；
2. 临近截止（今天截止）任务；
3. 逾期任务；
4. 时间冲突 / 时间不足（截止前可用时长不够）；
5. 任务拆分到多日且每日不超过可用时长；
6. 数据保存与读取（JSON 持久化）；
7. 优先级排序的确定性与平局打破；
8. 表单校验与调整前后对比。

运行方式:
    python test_study_planner.py
"""

import os
import datetime as dt
import tempfile

import study_planner as sp


# 简易断言计数
PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    """记录一次断言结果。

    参数:
        name: 用例名称
        cond: 断言条件（True 为通过）
        detail: 失败时的补充说明
    返回:
        无
    """
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"[通过] {name}")
    else:
        FAIL += 1
        print(f"[失败] {name}  {detail}")


def test_empty_task_list(today):
    """空任务列表：应得到空计划且不报错。"""
    sch = sp.build_schedule([], sp.sample_availability("A", today), today)
    all_empty = all(len(v) == 0 for v in sch["plan"].values())
    check("空任务列表产生空计划", all_empty and sch["unassigned"] == [])


def test_due_today(today):
    """今天截止的任务必须安排在今天，且优先级靠前。"""
    tasks = [
        sp.create_task(1, "今天截止的作业", sp.date_to_str(today), 2.0, 3, created_order=1),
        sp.create_task(2, "下周的报告", sp.date_to_str(today + dt.timedelta(days=6)), 2.0, 3, created_order=2),
    ]
    avail = sp.sample_availability("B", today)  # 宽松场景，容量充足
    sch = sp.build_schedule(tasks, avail, today)
    today_key = sp.date_to_str(today)
    names_today = [b["task_name"] for b in sch["plan"][today_key]]
    check("今天截止任务被排入今天", "今天截止的作业" in names_today, str(names_today))
    ranked_names = [t["name"] for t, _s, _r in sch["ranked"]]
    check("今天截止任务排在更远任务之前", ranked_names[0] == "今天截止的作业", str(ranked_names))
    # 得分依据应包含"今天截止"
    _, _, text = sch["ranked"][0]
    check("紧迫度依据说明含'今天截止'", "今天截止" in text, text)


def test_overdue_task(today):
    """逾期任务：应给出警告并安排在最早日期。"""
    tasks = [
        sp.create_task(1, "逾期的实验", sp.date_to_str(today - dt.timedelta(days=2)), 1.5, 4, created_order=1),
    ]
    avail = sp.sample_availability("B", today)
    sch = sp.build_schedule(tasks, avail, today)
    today_key = sp.date_to_str(today)
    blocks = sch["plan"][today_key]
    check("逾期任务安排在今天", any(b["task_name"] == "逾期的实验" for b in blocks), str(blocks))
    check("逾期任务产生警告", any("逾期" in w for w in sch["warnings"]), str(sch["warnings"]))
    _, score, text = sch["ranked"][0]
    urg, urg_text = sp.urgency_score(today - dt.timedelta(days=2), today)
    check("逾期任务紧迫度为 1.0 且依据说明含'逾期'",
          abs(urg - 1.0) < 1e-9 and "逾期" in urg_text and "逾期" in text,
          f"{urg} {urg_text} | {score} {text}")


def test_time_conflict(today):
    """时间不足：未完整安排的任务必须给出原因。"""
    tasks = [
        sp.create_task(1, "大作业A", sp.date_to_str(today + dt.timedelta(days=1)), 20.0, 5, created_order=1),
        sp.create_task(2, "小作业B", sp.date_to_str(today + dt.timedelta(days=1)), 1.0, 1, created_order=2),
    ]
    avail = {sp.date_to_str(today + dt.timedelta(days=i)): 1.0 for i in range(sp.WINDOW_DAYS)}
    sch = sp.build_schedule(tasks, avail, today)
    un_names = {u["task_name"] for u in sch["unassigned"]}
    check("时间不足时任务进入未安排列表", "大作业A" in un_names, str(sch["unassigned"]))
    reason = next((u["reason"] for u in sch["unassigned"] if u["task_name"] == "大作业A"), "")
    check("未安排原因说明缺口", ("不足" in reason or "缺口" in reason), reason)
    # 优先级低的小作业B不应抢占 A 的唯一窗口（A 得分更高，先分配）
    check("高优先级任务先获得时间", any(b["task_name"] == "大作业A" for b in sch["plan"][sp.date_to_str(today)]),
          str(sch["plan"][sp.date_to_str(today)]))


def test_split_across_days(today):
    """拆分：3 小时任务在每天 1 小时容量下应拆成 3 天，且不超容量。"""
    tasks = [sp.create_task(1, "需要拆分的复习", sp.date_to_str(today + dt.timedelta(days=4)), 3.0, 4, created_order=1)]
    avail = {sp.date_to_str(today + dt.timedelta(days=i)): 1.0 for i in range(sp.WINDOW_DAYS)}
    sch = sp.build_schedule(tasks, avail, today)
    days_used = [k for k, v in sch["plan"].items() if v]
    check("任务被拆分到多个日期", len(days_used) == 3, str(sch["plan"]))
    total = sum(b["hours"] for day in sch["plan"].values() for b in day)
    check("拆分后总时长等于预计耗时", abs(total - 3.0) < 1e-9, str(total))
    for k, usage in sch["usage"].items():
        if usage["used"] > usage["available"] + 1e-9:
            check("每天安排不超过可用时长", False, f"{k}: {usage}")
            return
    check("每天安排不超过可用时长", True)


def test_priority_tie_break(today):
    """平局打破：同得分时截止更早者优先，再按录入顺序。"""
    d1 = sp.date_to_str(today + dt.timedelta(days=3))
    d2 = sp.date_to_str(today + dt.timedelta(days=5))
    tasks = [
        sp.create_task(1, "后录入但截止早", d1, 1.0, 3, created_order=2),
        sp.create_task(2, "先录入但截止晚", d2, 1.0, 3, created_order=1),
    ]
    ranked = sp.rank_tasks(tasks, sp.RULE_COMPOSITE, today)
    names = [t["name"] for t, _s, _r in ranked]
    check("同分时截止更早者优先", names[0] == "后录入但截止早", str(names))


def test_persistence(today):
    """JSON 持久化：保存后读回内容一致；损坏文件回退空数据。"""
    tasks = sp.sample_tasks(today)
    data = sp.default_data()
    data["tasks"] = tasks
    data["availability"] = sp.sample_availability("A", today)
    data["change_log"] = ["测试日志"]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "data.json")
        ok = sp.save_data(data, path)
        check("保存 JSON 成功", ok)
        loaded = sp.load_data(path)
        check("读回任务条数一致", len(loaded["tasks"]) == len(tasks), str(len(loaded["tasks"])))
        check("读回第一条任务名一致", loaded["tasks"][0]["name"] == tasks[0]["name"])
        check("读回可用时间一致", loaded["availability"] == data["availability"])
        # 写入损坏内容后应回退
        with open(path, "w", encoding="utf-8") as f:
            f.write("{ 这不是合法 JSON")
        bad = sp.load_data(path)
        check("损坏 JSON 回退为空数据", bad["tasks"] == [])


def test_validation():
    """表单校验：非法名称/日期/耗时/重要程度均被拒绝。"""
    ok, msg = sp.validate_task_form("", "2026-03-12", "2", "3")
    check("空名称被拒绝", not ok and "名称" in msg, msg)
    ok, msg = sp.validate_task_form("任务", "2026-13-40", "2", "3")
    check("非法日期被拒绝", not ok and "日期" in msg, msg)
    ok, msg = sp.validate_task_form("任务", "2026-03-12", "-3", "3")
    check("非法耗时被拒绝", not ok and "耗时" in msg, msg)
    ok, msg = sp.validate_task_form("任务", "2026-03-12", "2", "9")
    check("非法重要程度被拒绝", not ok and "重要程度" in msg, msg)
    ok, msg = sp.validate_task_form("任务", "2026-03-12", "1.5", "4")
    check("合法表单通过", ok, msg)


def test_diff_and_explain(today):
    """调整前后对比：修改当天可用时长后应产生变化说明。"""
    tasks = [sp.create_task(1, "演示任务", sp.date_to_str(today + dt.timedelta(days=1)), 2.0, 5, created_order=1)]
    avail = sp.sample_availability("A", today)
    before = sp.build_schedule(tasks, avail, today)
    # 把今天可用时长清零：任务应从今天挪到之后的日期，计划必产生差异
    avail2 = dict(avail)
    avail2[sp.date_to_str(today)] = 0.0
    after = sp.build_schedule(tasks, avail2, today)
    diffs = sp.diff_plans(before, after)
    check("计划对比发现变化", len(diffs) > 0, str(diffs))
    lines = sp.explain_changes(diffs, ["将今天可用时长减少 2 小时"])
    check("调整说明包含操作记录", any("操作记录" in l for l in lines), str(lines))
    check("调整说明包含计划变化", any("计划变化" in l for l in lines), str(lines))


def test_done_task_excluded(today):
    """已完成任务不再进入排程与排名。"""
    tasks = [
        sp.create_task(1, "已完成的任务", sp.date_to_str(today + dt.timedelta(days=1)), 2.0, 5,
                       status="done", created_order=1),
        sp.create_task(2, "未完成的任务", sp.date_to_str(today + dt.timedelta(days=1)), 1.0, 2, created_order=2),
    ]
    sch = sp.build_schedule(tasks, sp.sample_availability("B", today), today)
    names = [t["name"] for t, _s, _r in sch["ranked"]]
    all_blocks = [b["task_name"] for day in sch["plan"].values() for b in day]
    check("已完成任务不参与排名", names == ["未完成的任务"], str(names))
    check("已完成任务不进入计划", "已完成的任务" not in all_blocks, str(all_blocks))


def test_importance_range(today):
    """重要程度影响综合得分：重要 5 应高于重要 1（同一截止日期）。"""
    d = sp.date_to_str(today + dt.timedelta(days=3))
    high = sp.create_task(1, "重要任务", d, 1.0, 5, created_order=1)
    low = sp.create_task(2, "不重要任务", d, 1.0, 1, created_order=2)
    s_high, _ = sp.priority_score(sp.RULE_COMPOSITE, high, today)
    s_low, _ = sp.priority_score(sp.RULE_COMPOSITE, low, today)
    check("重要程度高得分更高", s_high > s_low, f"{s_high} vs {s_low}")


def main():
    """运行全部测试并打印汇总。"""
    today = dt.date.today()
    print("=" * 56)
    print("study_planner 测试开始 | 基准日期:", sp.date_to_str(today))
    print("=" * 56)
    test_empty_task_list(today)
    test_due_today(today)
    test_overdue_task(today)
    test_time_conflict(today)
    test_split_across_days(today)
    test_priority_tie_break(today)
    test_persistence(today)
    test_validation()
    test_diff_and_explain(today)
    test_done_task_excluded(today)
    test_importance_range(today)
    print("=" * 56)
    print(f"测试汇总：通过 {PASS} 项，失败 {FAIL} 项")
    print("=" * 56)
    return FAIL == 0


if __name__ == "__main__":
    ok = main()
    raise SystemExit(0 if ok else 1)
