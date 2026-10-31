# -*- coding: utf-8 -*-
"""
学习任务智能排程与动态调整工具（核心逻辑 + 图形界面）

============================
模块说明
============================
本程序面向"未来七天"的学习任务排程场景：
1. 任务管理：添加 / 修改 / 完成 / 删除任务，记录任务名称、截止日期、
   预计耗时、重要程度与完成状态；
2. 可用时间：录入未来七天每天可用于学习的时长，数据以 JSON 持久化；
3. 优先级规则：自定可解释的综合打分（重要程度 + 截近度），
   并提供"截止优先""重要优先"两种对照规则；
4. 排程算法：按优先级把未完成任务贪心分配到截止日前的可用时间，
   允许把一个任务拆分到不同日期，且每天安排总时长不超过当天可用时长；
5. 计划展示：显示每日计划、优先级依据，以及未安排任务与原因；
6. 动态调整：修改任务 / 可用时长后重新生成计划，并给出调整前后的变化说明。

============================
使用方法
============================
    python study_planner.py            启动图形界面
    python study_planner.py --demo     在命令行输出示例排程演示
    python study_planner.py --test     运行内置快速自检

数据文件 study_planner_data.json 保存在本脚本所在目录。

============================
设计要点
============================
- 纯 Python 标准库实现（tkinter / json / datetime），无需安装第三方依赖；
- 优先级得分与排程结果均带"依据"文本，保证规则可解释；
- 排程采用确定性贪心：同分任务按截止日期、重要程度、录入序号依次打破平局；
- 时间粒度为 0.5 小时，便于拆分与展示。
"""

import json
import os
import sys
import datetime as dt
import tkinter as tk
from tkinter import ttk, messagebox

# ============================
# 常量定义
# ============================

# 数据文件路径：与脚本同目录，方便随项目一起拷贝
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "study_planner_data.json")

# 排程窗口：未来七天（含今天）
WINDOW_DAYS = 7

# 时间粒度（小时）：任务耗时与每日安排均按 0.5 小时对齐
TIME_SLOT = 0.5

# 重要程度取值范围
IMPORTANCE_MIN = 1
IMPORTANCE_MAX = 5

# 综合优先级规则中两种因素的权重（重要程度 / 紧迫度）
W_IMPORTANCE = 0.5
W_URGENCY = 0.5

# 可用规则名称
RULE_COMPOSITE = "综合优先"
RULE_DEADLINE = "截止优先"
RULE_IMPORTANCE = "重要优先"
ALL_RULES = (RULE_COMPOSITE, RULE_DEADLINE, RULE_IMPORTANCE)

WEEKDAY_CN = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")

# 界面配色（浅色主题，便于截图与阅读）
CLR_BG = "#F5F7FB"
CLR_CARD = "#FFFFFF"
CLR_INK = "#1F2937"
CLR_SUB = "#6B7280"
CLR_ACCENT = "#2F6FED"
CLR_ACCENT_SOFT = "#E8EFFD"
CLR_WARN = "#D97706"
CLR_DANGER = "#DC2626"
CLR_OK = "#16A34A"
CLR_LINE = "#E5E7EB"
FONT_FAMILY = "Microsoft YaHei UI"


# ============================
# 数据模型与校验
# ============================

def is_int_text(raw):
    """判断文本是否为整数（不使用异常做流程控制）。

    参数:
        raw: 待判断的字符串
    返回:
        bool: 是整数文本返回 True，否则 False
    """
    s = str(raw).strip()
    return s.lstrip("+-").isdigit() and s.lstrip("+-") != ""


def is_float_text(raw):
    """判断文本是否为非负浮点数（不使用异常做流程控制）。

    参数:
        raw: 待判断的字符串
    返回:
        bool: 是数字文本返回 True，否则 False
    """
    s = str(raw).strip()
    if s == "":
        return False
    if s.count(".") > 1:
        return False
    body = s.replace(".", "", 1)
    return body != "" and body.isdigit()


def parse_float(raw, default=0.0):
    """把文本安全地转成浮点数。

    参数:
        raw: 待转换文本
        default: 转换失败时的返回值
    返回:
        float: 转换结果
    """
    if is_float_text(raw):
        return float(str(raw).strip())
    return default


def is_valid_date(text):
    """判断文本是否为合法日期（YYYY-MM-DD）。

    参数:
        text: 待判断文本
    返回:
        bool: 合法返回 True
    """
    s = str(text).strip()
    if len(s) != 10 or s[4] != "-" or s[7] != "-":
        return False
    y, m, d = s.split("-")
    if not (is_int_text(y) and is_int_text(m) and is_int_text(d)):
        return False
    try:
        dt.date(int(y), int(m), int(d))
    except ValueError:
        return False
    return True


def date_to_str(day):
    """把 date 对象格式化为 YYYY-MM-DD 文本。

    参数:
        day: datetime.date 对象
    返回:
        str: 形如 '2026-03-12' 的日期文本
    """
    return day.strftime("%Y-%m-%d")


def str_to_date(text):
    """把 YYYY-MM-DD 文本转成 date 对象；非法时返回 None。

    参数:
        text: 日期文本
    返回:
        datetime.date 或 None
    """
    if not is_valid_date(text):
        return None
    y, m, d = str(text).strip().split("-")
    return dt.date(int(y), int(m), int(d))


def weekday_cn(day):
    """返回日期对应的中文星期。

    参数:
        day: datetime.date 对象
    返回:
        str: 例如 '周一'
    """
    return WEEKDAY_CN[day.weekday()]


def round_slot(hours):
    """把小时数对齐到时间粒度（0.5 小时），避免浮点误差。

    参数:
        hours: 原始小时数
    返回:
        float: 对齐后的小时数
    """
    steps = round(float(hours) / TIME_SLOT)
    return round(steps * TIME_SLOT, 2)


def create_task(task_id, name, deadline, hours, importance, status="pending", created_order=0):
    """构造一个任务字典。

    参数:
        task_id: 任务编号（整数）
        name: 任务名称
        deadline: 截止日期文本 'YYYY-MM-DD'
        hours: 预计耗时（小时）
        importance: 重要程度 1~5
        status: 状态 'pending' 或 'done'
        created_order: 录入顺序（用于排序打破平局）
    返回:
        dict: 任务字典
    """
    return {
        "id": int(task_id),
        "name": str(name).strip(),
        "deadline": str(deadline).strip(),
        "hours": round_slot(hours),
        "importance": int(importance),
        "status": str(status),
        "created_order": int(created_order),
    }


def validate_task_form(name, deadline, hours, importance):
    """校验任务表单输入。

    参数:
        name: 任务名称
        deadline: 截止日期文本
        hours: 预计耗时文本
        importance: 重要程度文本
    返回:
        (bool, str): (是否合法, 错误提示或空串)
    """
    if str(name).strip() == "":
        return False, "任务名称不能为空"
    if not is_valid_date(deadline):
        return False, "截止日期需为 YYYY-MM-DD 格式的合法日期"
    if not is_float_text(hours):
        return False, "预计耗时需为数字（小时）"
    h = parse_float(hours, -1)
    if h <= 0:
        return False, "预计耗时必须大于 0"
    if h > 100:
        return False, "预计耗时过大（单任务不超过 100 小时）"
    if not is_int_text(importance):
        return False, "重要程度需为 1~5 的整数"
    v = int(str(importance).strip())
    if v < IMPORTANCE_MIN or v > IMPORTANCE_MAX:
        return False, "重要程度需为 1~5 的整数"
    return True, ""


# ============================
# 持久化（JSON 读写）
# ============================

def default_data():
    """返回一份空的程序数据结构。

    参数:
        无
    返回:
        dict: 含 tasks / availability / change_log 三个字段
    """
    today = dt.date.today()
    return {
        "tasks": [],
        "availability": {date_to_str(today + dt.timedelta(days=i)): 2.0 for i in range(WINDOW_DAYS)},
        "change_log": [],
    }


def load_data(path=DATA_FILE):
    """从 JSON 文件读取程序数据；文件缺失或损坏时回退为空数据。

    参数:
        path: JSON 文件路径
    返回:
        dict: 程序数据字典
    """
    if not os.path.exists(path):
        return default_data()
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        # 文件不可读或 JSON 损坏：不阻塞启动，回到空数据
        return default_data()
    data = default_data()
    if isinstance(raw, dict):
        if isinstance(raw.get("tasks"), list):
            data["tasks"] = [t for t in raw["tasks"] if isinstance(t, dict)]
        if isinstance(raw.get("availability"), dict):
            data["availability"] = raw["availability"]
        if isinstance(raw.get("change_log"), list):
            data["change_log"] = [str(x) for x in raw["change_log"][-50:]]
    return data


def save_data(data, path=DATA_FILE):
    """把程序数据写入 JSON 文件（中文不转义、缩进 2 空格）。

    参数:
        data: 程序数据字典
        path: JSON 文件路径
    返回:
        bool: 写入成功返回 True
    """
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except OSError:
        return False
    return True


# ============================
# 优先级规则（可解释打分）
# ============================

def urgency_score(deadline, today):
    """计算紧迫度得分（0~1，越接近截止越接近 1）。

    规则：以排程窗口 7 天为基准，
        剩余天数 < 0（逾期）或 = 0（今天截止）→ 1.0
        剩余天数 d ∈ [1, 6] → (7 - d) / 7
        剩余天数 ≥ 7 → 0.05（仍在窗口外，但保留微弱得分区分）

    参数:
        deadline: 截止日期 datetime.date
        today: 今天 datetime.date
    返回:
        (float, str): (紧迫度得分, 依据文本)
    """
    days_left = (deadline - today).days
    if days_left < 0:
        return 1.0, f"已逾期 {-days_left} 天，紧迫度按 1.0 计"
    if days_left == 0:
        return 1.0, "今天截止，紧迫度 1.0"
    if days_left < WINDOW_DAYS:
        score = (WINDOW_DAYS - days_left) / WINDOW_DAYS
        return round(score, 3), f"距截止 {days_left} 天，紧迫度 (7-{days_left})/7={score:.2f}"
    return 0.05, f"距截止 {days_left} 天（超出 7 天窗口），紧迫度取基准值 0.05"


def priority_score(rule, task, today):
    """按指定规则计算任务优先级得分与依据。

    参数:
        rule: 规则名（综合优先 / 截止优先 / 重要优先）
        task: 任务字典
        today: 今天 datetime.date
    返回:
        (float, str): (得分, 依据文本)
    """
    deadline = str_to_date(task.get("deadline"))
    imp = int(task.get("importance", 3))
    if deadline is None:
        return 0.0, "截止日期非法，优先级置 0"
    urg, urg_text = urgency_score(deadline, today)

    if rule == RULE_IMPORTANCE:
        score = imp / IMPORTANCE_MAX
        return round(score, 3), f"重要程度 {imp}/5 = {score:.2f}（同重要程度时截止更早者优先）"

    if rule == RULE_DEADLINE:
        # 越早截止得分越高：7 天内按 (7 - 剩余天数) / 7
        score = 1.0 if (deadline - today).days <= 0 else max(0.0, (WINDOW_DAYS - (deadline - today).days) / WINDOW_DAYS)
        return round(score, 3), f"截止日期 {task['deadline']}（越早越优先），{urg_text}"

    # 默认：综合优先 = 0.5 × 重要程度归一 + 0.5 × 紧迫度
    imp_norm = imp / IMPORTANCE_MAX
    score = W_IMPORTANCE * imp_norm + W_URGENCY * urg
    text = (f"重要程度 {imp}/5={imp_norm:.2f}×{W_IMPORTANCE} + {urg_text}×{W_URGENCY}"
            f" = {score:.3f}")
    return round(score, 3), text


def sort_key_for_rule(rule, task, today):
    """生成排序键：得分降序；平局时按截止日期升序、重要程度降序、录入顺序升序。

    参数:
        rule: 规则名
        task: 任务字典
        today: 今天 datetime.date
    返回:
        tuple: 可用于 sorted 的排序键
    """
    score, _ = priority_score(rule, task, today)
    deadline = str_to_date(task.get("deadline")) or dt.date(2100, 1, 1)
    return (-score, deadline, -int(task.get("importance", 0)), int(task.get("created_order", 0)))


def rank_tasks(tasks, rule, today):
    """对任务按规则排名。

    参数:
        tasks: 任务字典列表
        rule: 规则名
        today: 今天 datetime.date
    返回:
        list: 每项为 (任务字典, 得分, 依据文本)，已按优先级从高到低排序
    """
    pending = [t for t in tasks if t.get("status") != "done"]
    ranked = sorted(pending, key=lambda t: sort_key_for_rule(rule, t, today))
    result = []
    for t in ranked:
        score, text = priority_score(rule, t, today)
        result.append((t, score, text))
    return result


# ============================
# 排程算法（贪心 + 拆分）
# ============================

def build_schedule(tasks, availability, today, rule=RULE_COMPOSITE):
    """把未完成任务分配到未来七天的可用时间内。

    算法（确定性贪心）：
        1. 按优先级规则对未完成任务降序排名；
        2. 对每个任务，在 [今天, min(截止日, 今天+6)] 区间内，从最早日期起
           逐日占用剩余可用时长，允许把任务拆分到多天（粒度 0.5 小时）；
        3. 逾期任务按 [今天, 今天+6] 安排并附加逾期警告；
        4. 每天安排总时长不超过当天可用时长；
        5. 无法排完的任务进入 unassigned，并给出原因。

    参数:
        tasks: 任务字典列表
        availability: {日期文本: 当天可用小时} 字典
        today: 今天 datetime.date
        rule: 优先级规则名
    返回:
        dict: {
            'plan': {日期文本: [{'task_id','task_name','hours'}...]},
            'usage': {日期文本: {'available','used','left'}},
            'unassigned': [{'task_id','task_name','need','assigned','reason'}...],
            'warnings': [str...],
            'ranked': [(任务, 得分, 依据)...],
        }
    """
    window = [today + dt.timedelta(days=i) for i in range(WINDOW_DAYS)]
    window_keys = [date_to_str(d) for d in window]

    # 每日剩余可用时长（对齐到 0.5h，且不为负）
    avail = {}
    for key in window_keys:
        avail[key] = round_slot(max(0.0, parse_float(availability.get(key, 0), 0.0)))
    used = {key: 0.0 for key in window_keys}
    plan = {key: [] for key in window_keys}
    warnings = []
    unassigned = []

    ranked = rank_tasks(tasks, rule, today)

    for task, score, _ in ranked:
        deadline = str_to_date(task.get("deadline"))
        need = round_slot(task.get("hours", 0))
        if need <= 0:
            continue
        if deadline is None:
            unassigned.append({
                "task_id": task["id"], "task_name": task["name"],
                "need": need, "assigned": 0.0,
                "reason": "截止日期非法，无法排程，请修改任务",
            })
            continue

        # 可安排区间：今天 ~ 截止日（含当天），逾期则覆盖整个七天窗口
        if deadline < today:
            start, end = today, window[-1]
            warnings.append(f"任务『{task['name']}』已逾期 {(today - deadline).days} 天，已排入最早可用时间")
        else:
            start, end = today, min(deadline, window[-1])

        assigned = 0.0
        cursor = start
        while cursor <= end and assigned < need:
            key = date_to_str(cursor)
            free = round_slot(avail[key] - used[key])
            if free > 0:
                take = round_slot(min(free, need - assigned))
                if take > 0:
                    plan[key].append({
                        "task_id": task["id"],
                        "task_name": task["name"],
                        "hours": take,
                    })
                    used[key] = round_slot(used[key] + take)
                    assigned = round_slot(assigned + take)
            cursor += dt.timedelta(days=1)

        if assigned <= 0:
            unassigned.append({
                "task_id": task["id"], "task_name": task["name"],
                "need": need, "assigned": 0.0,
                "reason": f"截止日期 {task['deadline']} 前的可用时长不足，无法安排（需要 {need} 小时）",
            })
        elif assigned < need:
            gap = round_slot(need - assigned)
            unassigned.append({
                "task_id": task["id"], "task_name": task["name"],
                "need": need, "assigned": assigned,
                "reason": (f"截止日期 {task['deadline']} 前仅能安排 {assigned}/{need} 小时，"
                           f"缺口 {gap} 小时；建议延长截止日期或增加当天可用时长"),
            })

    usage = {k: {"available": avail[k], "used": used[k], "left": round_slot(avail[k] - used[k])} for k in window_keys}
    return {
        "plan": plan,
        "usage": usage,
        "unassigned": unassigned,
        "warnings": warnings,
        "ranked": ranked,
    }


# ============================
# 调整前后对比（差异说明）
# ============================

def plan_to_task_day(schedule):
    """把计划表转换为 {任务编号: {'name': 任务名, 'days': {日期: 小时}}} 便于对比。

    参数:
        schedule: build_schedule 的返回值
    返回:
        dict: {任务编号: {'name': 任务名, 'days': {日期文本: 小时}}}
    """
    mapping = {}
    plan = schedule.get("plan", {}) if schedule else {}
    for key in sorted(plan.keys()):
        for block in plan[key]:
            tid = block["task_id"]
            entry = mapping.setdefault(tid, {"name": block["task_name"], "days": {}})
            entry["days"][key] = round_slot(entry["days"].get(key, 0.0) + block["hours"])
    return mapping


def diff_plans(old_schedule, new_schedule):
    """比较两版计划，生成结构化差异。

    参数:
        old_schedule: 旧计划（可为 None）
        new_schedule: 新计划
    返回:
        list: 每项为 {'task_name', 'changes': [str...], 'added', 'removed', 'moved'}
    """
    old_map = plan_to_task_day(old_schedule) if old_schedule else {}
    new_map = plan_to_task_day(new_schedule) if new_schedule else {}
    ids = sorted(set(old_map.keys()) | set(new_map.keys()))
    diffs = []
    for tid in ids:
        old_days = (old_map.get(tid) or {"days": {}})["days"]
        new_days = (new_map.get(tid) or {"days": {}})["days"]
        name = (new_map.get(tid) or old_map.get(tid) or {"name": f"任务#{tid}"})["name"]
        changes = []
        added, removed, moved = 0.0, 0.0, 0.0
        for key in sorted(set(old_days.keys()) | set(new_days.keys())):
            o = old_days.get(key, 0.0)
            n = new_days.get(key, 0.0)
            if abs(o - n) < 1e-9:
                continue
            if o == 0:
                changes.append(f"{key} 新增安排 {n} 小时")
                added = round_slot(added + n)
            elif n == 0:
                changes.append(f"{key} 移除安排 {o} 小时")
                removed = round_slot(removed + o)
            else:
                delta = round_slot(n - o)
                sign = "+" if delta > 0 else ""
                changes.append(f"{key} 由 {o} 小时变为 {n} 小时（{sign}{delta}）")
                moved = round_slot(moved + abs(delta))
        if changes:
            diffs.append({
                "task_name": name,
                "changes": changes,
                "added": added,
                "removed": removed,
                "moved": moved,
            })
    return diffs


def explain_changes(diffs, change_log):
    """把计划差异与用户操作日志合并成可读的调整说明。

    参数:
        diffs: diff_plans 的返回值
        change_log: 用户操作日志（字符串列表，最新在后）
    返回:
        list[str]: 调整说明，每条一句
    """
    lines = []
    recent = change_log[-6:] if change_log else []
    if recent:
        lines.append("【本次调整前的操作记录】")
        for item in recent:
            lines.append("  · " + item)
    if not diffs:
        lines.append("【计划变化】本次排程结果与上一版一致，没有变化。")
        return lines
    lines.append("【计划变化】")
    for d in diffs:
        head = f"『{d['task_name']}』: " + "；".join(d["changes"])
        lines.append("  · " + head)
    lines.append("说明：以上变化由排程算法按最新优先级与可用时间重新分配得到；"
                 "每天安排总时长仍严格不超过当天可用时长。")
    return lines


# ============================
# 示例数据（自行构造，不含任何真实私人日程）
# ============================

def sample_tasks(base_day=None):
    """构造示例任务（8 条，不同截止日期与重要程度）。

    参数:
        base_day: 基准日期（默认今天）
    返回:
        list: 任务字典列表
    """
    base = base_day or dt.date.today()
    raw = [
        ("高等数学第三章习题", 3, 4.0, 5),
        ("英语阅读报告", 5, 3.0, 4),
        ("Python 课程项目", 7, 6.0, 5),
        ("线性代数复习", 2, 2.0, 3),
        ("政治课论文提纲", 6, 2.5, 2),
        ("体育理论作业", 1, 1.0, 3),
        ("实验报告整理", 4, 3.0, 4),
        ("选修课阅读笔记", 7, 2.0, 1),
    ]
    tasks = []
    for i, (name, offset, hours, imp) in enumerate(raw, start=1):
        tasks.append(create_task(
            task_id=i,
            name=name,
            deadline=date_to_str(base + dt.timedelta(days=offset)),
            hours=hours,
            importance=imp,
            status="pending",
            created_order=i,
        ))
    return tasks


def sample_availability(scenario="A", base_day=None):
    """构造示例可用时间设置（两种场景）。

    场景 A（紧张周）：工作日 2 小时、周末 4 小时，其中两天仅 1 小时；
    场景 B（宽松周）：工作日 4 小时、周末 6 小时。

    参数:
        scenario: 'A' 或 'B'
        base_day: 基准日期（默认今天）
    返回:
        dict: {日期文本: 可用小时}
    """
    base = base_day or dt.date.today()
    result = {}
    for i in range(WINDOW_DAYS):
        day = base + dt.timedelta(days=i)
        is_weekend = day.weekday() >= 5
        if scenario == "B":
            hours = 6.0 if is_weekend else 4.0
        else:
            if i in (1, 4):
                hours = 1.0
            else:
                hours = 4.0 if is_weekend else 2.0
        result[date_to_str(day)] = hours
    return result


# ============================
# 命令行演示（--demo）
# ============================

def render_schedule_text(schedule, title):
    """把计划渲染成等宽文本（用于 --demo 与报告截图）。

    参数:
        schedule: build_schedule 返回值
        title: 标题
    返回:
        str: 多行文本
    """
    lines = ["=" * 60, title, "=" * 60]
    plan = schedule["plan"]
    for key in sorted(plan.keys()):
        usage = schedule["usage"][key]
        day = str_to_date(key)
        head = f"{key}（{weekday_cn(day)}） 可用 {usage['available']}h / 已排 {usage['used']}h / 剩余 {usage['left']}h"
        lines.append(head)
        lines.append("-" * 60)
        if not plan[key]:
            lines.append("    （当天没有安排）")
        for block in plan[key]:
            lines.append(f"    · {block['task_name']:<14} {block['hours']:>4} 小时")
        lines.append("")
    if schedule["unassigned"]:
        lines.append("【未能完整安排的任务】")
        for u in schedule["unassigned"]:
            lines.append(f"  · {u['task_name']}（需要 {u['need']}h，已安排 {u['assigned']}h）")
            lines.append(f"    原因：{u['reason']}")
    else:
        lines.append("【未能完整安排的任务】无，全部任务已排入计划。")
    for w in schedule["warnings"]:
        lines.append(f"[提示] {w}")
    return "\n".join(lines)


def run_demo():
    """命令行演示：展示两种可用时间设置下的排程结果与调整对比。

    参数:
        无
    返回:
        无（直接打印）
    """
    today = dt.date.today()
    tasks = sample_tasks(today)
    print("【示例任务】共", len(tasks), "条（自行构造，不含真实私人日程）")
    for t in tasks:
        print(f"  #{t['id']} {t['name']} | 截止 {t['deadline']} | {t['hours']}h | 重要 {t['importance']}")

    for scen, label in (("A", "场景 A：紧张周"), ("B", "场景 B：宽松周")):
        avail = sample_availability(scen, today)
        sch = build_schedule(tasks, avail, today)
        print()
        print(render_schedule_text(sch, f"排程结果 · {label}"))

    # 演示动态调整：把高等数学科目截止日期推后 + 修改某天可用时长
    print()
    print("=" * 60)
    print("动态调整演示：修改任务截止日期与当天可用时长后重新排程")
    print("=" * 60)
    avail = sample_availability("A", today)
    before = build_schedule(tasks, avail, today)
    edited = [dict(t) for t in tasks]
    for t in edited:
        if t["name"] == "高等数学第三章习题":
            t["deadline"] = date_to_str(today + dt.timedelta(days=5))
    change_log = ["将『高等数学第三章习题』截止日期延后至 " + date_to_str(today + dt.timedelta(days=5))]
    key0 = date_to_str(today)
    avail[key0] = max(0.0, avail[key0] - 1.0)
    change_log.append(f"将 {key0} 可用时长减少 1.0 小时")
    after = build_schedule(edited, avail, today)
    diffs = diff_plans(before, after)
    for line in explain_changes(diffs, change_log):
        print(line)


# ============================
# 图形界面（tkinter + ttk）
# ============================

class StudyPlannerApp(tk.Tk):
    """学习任务智能排程工具的主窗口。

    四个视图：
        1. 任务管理：增删改查、标记完成；
        2. 可用时间：录入未来七天可用时长，提供两种示例场景；
        3. 每日计划：七日卡片 + 未安排任务及原因；
        4. 优先级与调整：得分依据、规则对比、调整前后变化。
    """

    def __init__(self):
        """初始化窗口、数据与界面。"""
        super().__init__()
        self.title("学习任务智能排程与动态调整工具")
        self.geometry("1220x840")
        self.minsize(1080, 760)
        self.configure(bg=CLR_BG)

        # 载入持久化数据
        self.data = load_data(DATA_FILE)
        self._ensure_window_availability()
        self.next_id = (max([t.get("id", 0) for t in self.data["tasks"]] or [0]) + 1)
        self.today = dt.date.today()

        # 排程结果缓存：当前计划 / 上一版计划（用于对比）
        self.current_plan = None
        self.last_plan = None
        self.current_rule = RULE_COMPOSITE

        self._build_styles()
        self._build_ui()
        self._refresh_task_table()
        self._refresh_avail_rows()
        self._generate_plan(silent=True)
        self.status("就绪。数据文件：" + DATA_FILE)

    # ---------- 基础工具 ----------

    def status(self, text):
        """更新底部状态栏。

        参数:
            text: 状态文本
        返回:
            无
        """
        self.status_var.set(text)

    def log_change(self, text):
        """记录一次用户操作（用于调整说明）。

        参数:
            text: 操作描述
        返回:
            无
        """
        stamp = dt.datetime.now().strftime("%H:%M")
        self.data["change_log"].append(f"[{stamp}] {text}")
        # 只保留最近 50 条，避免日志无限增长
        self.data["change_log"] = self.data["change_log"][-50:]

    def _ensure_window_availability(self):
        """保证可用时间表覆盖未来七天（滚动日期窗口）。"""
        today = dt.date.today()
        keys = [date_to_str(today + dt.timedelta(days=i)) for i in range(WINDOW_DAYS)]
        new_avail = {}
        for k in keys:
            if k in self.data["availability"]:
                new_avail[k] = parse_float(self.data["availability"][k], 2.0)
            else:
                new_avail[k] = 2.0
        self.data["availability"] = new_avail

    # ---------- 样式与整体布局 ----------

    def _build_styles(self):
        """配置 ttk 主题样式（浅色卡片风）。"""
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TNotebook", background=CLR_BG, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(18, 10), font=(FONT_FAMILY, 11))
        style.map("TNotebook.Tab", background=[("selected", CLR_CARD)])
        style.configure("TFrame", background=CLR_BG)
        style.configure("Card.TFrame", background=CLR_CARD)
        style.configure("TLabel", background=CLR_BG, foreground=CLR_INK, font=(FONT_FAMILY, 10))
        style.configure("Card.TLabel", background=CLR_CARD, foreground=CLR_INK, font=(FONT_FAMILY, 10))
        style.configure("Title.TLabel", background=CLR_CARD, foreground=CLR_INK, font=(FONT_FAMILY, 13, "bold"))
        style.configure("Sub.TLabel", background=CLR_CARD, foreground=CLR_SUB, font=(FONT_FAMILY, 9))
        style.configure("TButton", font=(FONT_FAMILY, 10), padding=(12, 6))
        style.configure("Accent.TButton", font=(FONT_FAMILY, 10, "bold"), padding=(14, 7))
        style.configure("Treeview", font=(FONT_FAMILY, 10), rowheight=28, background=CLR_CARD,
                        fieldbackground=CLR_CARD, foreground=CLR_INK)
        style.configure("Treeview.Heading", font=(FONT_FAMILY, 10, "bold"), background=CLR_ACCENT_SOFT,
                        foreground=CLR_INK)
        style.configure("TCheckbutton", background=CLR_CARD, font=(FONT_FAMILY, 10))
        style.configure("TRadiobutton", background=CLR_CARD, font=(FONT_FAMILY, 10))

    def _build_ui(self):
        """搭建顶部标题栏、选项卡与底部状态栏。"""
        top = tk.Frame(self, bg=CLR_ACCENT, height=64)
        top.pack(fill="x")
        top.pack_propagate(False)
        tk.Label(top, text="学习任务智能排程与动态调整工具",
                 bg=CLR_ACCENT, fg="white", font=(FONT_FAMILY, 16, "bold")).pack(side="left", padx=24)
        tk.Label(top, text="未来 7 天 · 可解释优先级 · 动态重排",
                 bg=CLR_ACCENT, fg="#DCE7FF", font=(FONT_FAMILY, 10)).pack(side="left", padx=8)

        tk.Button(top, text="保存数据", command=self._on_save,
                  bg="#4B84F0", fg="white", relief="flat", font=(FONT_FAMILY, 10), padx=16, pady=6).pack(side="right", padx=16, pady=14)
        tk.Button(top, text="载入示例任务", command=self._on_load_sample,
                  bg="#3B76E0", fg="white", relief="flat", font=(FONT_FAMILY, 10), padx=12, pady=6).pack(side="right", padx=4, pady=14)

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=16, pady=(12, 0))

        self.tab_tasks = ttk.Frame(self.notebook)
        self.tab_avail = ttk.Frame(self.notebook)
        self.tab_plan = ttk.Frame(self.notebook)
        self.tab_review = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_tasks, text="① 任务管理")
        self.notebook.add(self.tab_avail, text="② 可用时间")
        self.notebook.add(self.tab_plan, text="③ 每日计划")
        self.notebook.add(self.tab_review, text="④ 优先级与调整")

        self._build_tasks_tab()
        self._build_avail_tab()
        self._build_plan_tab()
        self._build_review_tab()

        self.status_var = tk.StringVar()
        bar = tk.Frame(self, bg=CLR_LINE, height=28)
        bar.pack(fill="x", side="bottom")
        tk.Label(bar, textvariable=self.status_var, bg=CLR_BG, fg=CLR_SUB,
                 font=(FONT_FAMILY, 9), anchor="w").pack(fill="x", padx=12, pady=2)

    # ---------- 视图 1：任务管理 ----------

    def _build_tasks_tab(self):
        """搭建任务管理页：任务表格 + 编辑表单。"""
        wrap = ttk.Frame(self.tab_tasks)
        wrap.pack(fill="both", expand=True, padx=12, pady=12)

        left = ttk.Frame(wrap)
        left.pack(side="left", fill="both", expand=True)
        cols = ("id", "name", "deadline", "hours", "importance", "status")
        self.task_table = ttk.Treeview(left, columns=cols, show="headings", selectmode="browse")
        heads = {"id": "编号", "name": "任务名称", "deadline": "截止日期",
                 "hours": "预计耗时(h)", "importance": "重要程度", "status": "状态"}
        widths = {"id": 56, "name": 220, "deadline": 110, "hours": 96, "importance": 88, "status": 88}
        for c in cols:
            self.task_table.heading(c, text=heads[c])
            self.task_table.column(c, width=widths[c], anchor="center" if c != "name" else "w")
        self.task_table.pack(fill="both", expand=True)
        self.task_table.bind("<<TreeviewSelect>>", self._on_task_select)

        right = tk.Frame(wrap, bg=CLR_CARD, padx=16, pady=14, highlightbackground=CLR_LINE, highlightthickness=1)
        right.pack(side="right", fill="y", padx=(12, 0))
        tk.Label(right, text="任务编辑", bg=CLR_CARD, font=(FONT_FAMILY, 12, "bold")).pack(anchor="w")

        self.var_name = tk.StringVar()
        self.var_deadline = tk.StringVar()
        self.var_hours = tk.StringVar()
        self.var_imp = tk.StringVar(value="3")

        def add_field(label, var):
            tk.Label(right, text=label, bg=CLR_CARD, fg=CLR_SUB, font=(FONT_FAMILY, 9)).pack(anchor="w", pady=(10, 2))
            tk.Entry(right, textvariable=var, font=(FONT_FAMILY, 10), width=22,
                     relief="solid", bd=1).pack(anchor="w")

        add_field("任务名称", self.var_name)
        add_field("截止日期（YYYY-MM-DD）", self.var_deadline)
        add_field("预计耗时（小时）", self.var_hours)
        add_field("重要程度（1~5）", self.var_imp)
        self.var_deadline.set(date_to_str(dt.date.today() + dt.timedelta(days=3)))

        btns = ttk.Frame(right)
        btns.pack(anchor="w", pady=14)
        ttk.Button(btns, text="添加任务", command=self._on_add_task).pack(fill="x", pady=3)
        ttk.Button(btns, text="保存修改", command=self._on_edit_task).pack(fill="x", pady=3)
        ttk.Button(btns, text="标记完成 / 取消", command=self._on_toggle_done).pack(fill="x", pady=3)
        ttk.Button(btns, text="删除选中", command=self._on_delete_task).pack(fill="x", pady=3)

        tk.Label(right, text="提示：选中表格行可载入右侧表单。",
                 bg=CLR_CARD, fg=CLR_SUB, font=(FONT_FAMILY, 8), wraplength=200, justify="left").pack(anchor="w", pady=(8, 0))

    def _refresh_task_table(self):
        """刷新任务表格内容。"""
        self.task_table.delete(*self.task_table.get_children())
        for t in sorted(self.data["tasks"], key=lambda x: x.get("id", 0)):
            status_cn = "已完成" if t.get("status") == "done" else "未完成"
            self.task_table.insert("", "end", iid=str(t["id"]), values=(
                t["id"], t["name"], t["deadline"], t["hours"], t["importance"], status_cn))

    def _on_task_select(self, _event):
        """选中任务行时把内容载入右侧表单。"""
        sel = self.task_table.selection()
        if not sel:
            return
        tid = int(sel[0])
        task = self._find_task(tid)
        if task is None:
            return
        self.var_name.set(task["name"])
        self.var_deadline.set(task["deadline"])
        self.var_hours.set(str(task["hours"]))
        self.var_imp.set(str(task["importance"]))

    def _find_task(self, tid):
        """按编号查找任务。

        参数:
            tid: 任务编号
        返回:
            dict 或 None
        """
        for t in self.data["tasks"]:
            if t.get("id") == tid:
                return t
        return None

    def _selected_task_id(self):
        """返回当前选中的任务编号；未选中返回 None。"""
        sel = self.task_table.selection()
        return int(sel[0]) if sel else None

    def _on_add_task(self):
        """添加新任务。"""
        ok, msg = validate_task_form(self.var_name.get(), self.var_deadline.get(),
                                     self.var_hours.get(), self.var_imp.get())
        if not ok:
            messagebox.showwarning("输入有误", msg)
            return
        task = create_task(
            task_id=self.next_id,
            name=self.var_name.get(),
            deadline=self.var_deadline.get(),
            hours=parse_float(self.var_hours.get()),
            importance=int(self.var_imp.get()),
            status="pending",
            created_order=self.next_id,
        )
        self.next_id += 1
        self.data["tasks"].append(task)
        self.log_change(f"添加任务『{task['name']}』（截止 {task['deadline']}，{task['hours']}h，重要 {task['importance']}）")
        self._refresh_task_table()
        self.status(f"已添加任务『{task['name']}』")

    def _on_edit_task(self):
        """保存对选中任务的修改。"""
        tid = self._selected_task_id()
        task = self._find_task(tid) if tid else None
        if task is None:
            messagebox.showinfo("提示", "请先在左侧选中一个任务")
            return
        ok, msg = validate_task_form(self.var_name.get(), self.var_deadline.get(),
                                     self.var_hours.get(), self.var_imp.get())
        if not ok:
            messagebox.showwarning("输入有误", msg)
            return
        old_desc = f"『{task['name']}』截止 {task['deadline']} / {task['hours']}h / 重要 {task['importance']}"
        changes = []
        if task["name"] != self.var_name.get().strip():
            changes.append(f"名称改为『{self.var_name.get().strip()}』")
        if task["deadline"] != self.var_deadline.get().strip():
            changes.append(f"截止日期 {task['deadline']} → {self.var_deadline.get().strip()}")
        new_hours = round_slot(parse_float(self.var_hours.get()))
        if abs(task["hours"] - new_hours) > 1e-9:
            changes.append(f"预计耗时 {task['hours']}h → {new_hours}h")
        new_imp = int(self.var_imp.get())
        if task["importance"] != new_imp:
            changes.append(f"重要程度 {task['importance']} → {new_imp}")
        if not changes:
            self.status("内容没有变化")
            return
        task["name"] = self.var_name.get().strip()
        task["deadline"] = self.var_deadline.get().strip()
        task["hours"] = new_hours
        task["importance"] = new_imp
        self.log_change(f"修改任务（原 {old_desc}）：" + "，".join(changes))
        self._refresh_task_table()
        self.status("任务已更新，可到『④ 优先级与调整』重新生成计划并查看变化")

    def _on_toggle_done(self):
        """切换选中任务的完成状态。"""
        tid = self._selected_task_id()
        task = self._find_task(tid) if tid else None
        if task is None:
            messagebox.showinfo("提示", "请先在左侧选中一个任务")
            return
        task["status"] = "done" if task.get("status") != "done" else "pending"
        state_cn = "已完成" if task["status"] == "done" else "未完成"
        self.log_change(f"将『{task['name']}』标记为{state_cn}")
        self._refresh_task_table()
        self.status(f"『{task['name']}』→ {state_cn}")

    def _on_delete_task(self):
        """删除选中任务。"""
        tid = self._selected_task_id()
        task = self._find_task(tid) if tid else None
        if task is None:
            messagebox.showinfo("提示", "请先在左侧选中一个任务")
            return
        if not messagebox.askyesno("确认删除", f"确定删除任务『{task['name']}』吗？"):
            return
        self.data["tasks"] = [t for t in self.data["tasks"] if t.get("id") != tid]
        self.log_change(f"删除任务『{task['name']}』")
        self._refresh_task_table()
        self.status(f"已删除任务『{task['name']}』")

    # ---------- 视图 2：可用时间 ----------

    def _build_avail_tab(self):
        """搭建可用时间页：七天输入行 + 场景预设按钮。"""
        wrap = ttk.Frame(self.tab_avail)
        wrap.pack(fill="both", expand=True, padx=12, pady=12)

        head = ttk.Frame(wrap)
        head.pack(fill="x")
        ttk.Label(head, text="未来七天每日可用学习时长（小时）",
                  style="Title.TLabel").pack(side="left")
        btns = ttk.Frame(head)
        btns.pack(side="right")
        ttk.Button(btns, text="示例场景 A：紧张周", command=lambda: self._apply_scenario("A")).pack(side="left", padx=4)
        ttk.Button(btns, text="示例场景 B：宽松周", command=lambda: self._apply_scenario("B")).pack(side="left", padx=4)
        ttk.Button(btns, text="全部设为 3 小时", command=self._apply_default_avail).pack(side="left", padx=4)

        self.avail_vars = {}
        grid = tk.Frame(wrap, bg=CLR_CARD, padx=18, pady=16, highlightbackground=CLR_LINE, highlightthickness=1)
        grid.pack(fill="both", expand=True, pady=(12, 0))

        for i, text in enumerate(("日期", "星期", "可用时长（h）", "说明")):
            tk.Label(grid, text=text, bg=CLR_CARD, fg=CLR_SUB, font=(FONT_FAMILY, 10, "bold"),
                     width=16 if i != 3 else 40, anchor="w").grid(row=0, column=i, padx=8, pady=6)

        self.avail_rows = []
        for i in range(WINDOW_DAYS):
            lbl_date = tk.Label(grid, text="", bg=CLR_CARD, font=(FONT_FAMILY, 10), width=16, anchor="w")
            lbl_week = tk.Label(grid, text="", bg=CLR_CARD, font=(FONT_FAMILY, 10), width=16, anchor="w")
            var = tk.StringVar(value="2.0")
            spin = tk.Spinbox(grid, textvariable=var, from_=0, to=24, increment=0.5,
                              width=10, font=(FONT_FAMILY, 10))
            lbl_hint = tk.Label(grid, text="", bg=CLR_CARD, fg=CLR_SUB, font=(FONT_FAMILY, 9), anchor="w")
            lbl_date.grid(row=i + 1, column=0, padx=8, pady=4, sticky="w")
            lbl_week.grid(row=i + 1, column=1, padx=8, pady=4, sticky="w")
            spin.grid(row=i + 1, column=2, padx=8, pady=4, sticky="w")
            lbl_hint.grid(row=i + 1, column=3, padx=8, pady=4, sticky="w")
            self.avail_rows.append((lbl_date, lbl_week, var, lbl_hint))
            self.avail_vars[i] = var

        tip = ttk.Label(wrap, text="提示：修改后点击『生成计划』；若要查看调整前后变化，请在『④ 优先级与调整』页操作。",
                        style="Sub.TLabel")
        tip.pack(anchor="w", pady=(10, 0))

    def _refresh_avail_rows(self):
        """刷新可用时间表格的日期与数值。"""
        today = dt.date.today()
        for i in range(WINDOW_DAYS):
            day = today + dt.timedelta(days=i)
            key = date_to_str(day)
            lbl_date, lbl_week, var, lbl_hint = self.avail_rows[i]
            lbl_date.config(text=key)
            lbl_week.config(text=weekday_cn(day))
            var.set(f"{parse_float(self.data['availability'].get(key, 2.0), 2.0):g}")
            hint = "周末" if day.weekday() >= 5 else "工作日"
            if i == 0:
                hint = "今天"
            lbl_hint.config(text=hint)

    def _collect_avail_from_ui(self):
        """把界面上的可用时长写回数据（非法输入按 0 处理）。"""
        today = dt.date.today()
        for i in range(WINDOW_DAYS):
            key = date_to_str(today + dt.timedelta(days=i))
            raw = self.avail_vars[i].get().strip()
            value = parse_float(raw, 0.0)
            if not is_float_text(raw) or value < 0:
                value = 0.0
            self.data["availability"][key] = round_slot(value)

    def _apply_scenario(self, scen):
        """套用示例可用时间场景。

        参数:
            scen: 'A'（紧张周）或 'B'（宽松周）
        返回:
            无
        """
        self.data["availability"] = sample_availability(scen)
        self._refresh_avail_rows()
        label = "紧张周" if scen == "A" else "宽松周"
        self.log_change(f"套用可用时间示例场景 {scen}（{label}）")
        self.status(f"已套用示例场景 {scen}（{label}）")

    def _apply_default_avail(self):
        """把每天可用时长统一设为 3 小时。"""
        today = dt.date.today()
        for i in range(WINDOW_DAYS):
            self.data["availability"][date_to_str(today + dt.timedelta(days=i))] = 3.0
        self._refresh_avail_rows()
        self.log_change("将未来七天可用时长统一设为 3 小时")
        self.status("已把每天可用时长设为 3 小时")

    def _on_save(self):
        """保存数据到 JSON 文件。"""
        self._collect_avail_from_ui()
        if save_data(self.data):
            self.status("数据已保存到 " + DATA_FILE)
        else:
            messagebox.showerror("保存失败", "无法写入数据文件，请检查磁盘权限")

    def _on_load_sample(self):
        """载入示例任务（覆盖当前任务列表）。"""
        if self.data["tasks"] and not messagebox.askyesno("确认", "载入示例任务会覆盖当前任务列表，继续吗？"):
            return
        self.data["tasks"] = sample_tasks(self.today)
        self.next_id = max(t["id"] for t in self.data["tasks"]) + 1
        self.log_change(f"载入示例任务（共 {len(self.data['tasks'])} 条）")
        self._refresh_task_table()
        self.status("已载入 8 条示例任务（自行构造，不含真实私人日程）")

    # ---------- 视图 3：每日计划 ----------

    def _build_plan_tab(self):
        """搭建每日计划页：七日卡片 + 未安排任务。"""
        wrap = ttk.Frame(self.tab_plan)
        wrap.pack(fill="both", expand=True, padx=12, pady=12)

        head = ttk.Frame(wrap)
        head.pack(fill="x")
        ttk.Label(head, text="未来七天每日计划", style="Title.TLabel").pack(side="left")
        ttk.Button(head, text="生成计划", style="Accent.TButton",
                   command=self._on_generate_clicked).pack(side="right")

        self.plan_cards_host = tk.Frame(wrap, bg=CLR_BG)
        self.plan_cards_host.pack(fill="both", expand=True, pady=(10, 0))

        self.plan_canvas = tk.Canvas(self.plan_cards_host, bg=CLR_BG, highlightthickness=0)
        self.plan_canvas.pack(fill="both", expand=True)

        bottom = tk.Frame(wrap, bg=CLR_CARD, highlightbackground=CLR_LINE, highlightthickness=1)
        bottom.pack(fill="x", pady=(10, 0))
        tk.Label(bottom, text="未能完整安排的任务与原因", bg=CLR_CARD,
                 font=(FONT_FAMILY, 11, "bold")).pack(anchor="w", padx=12, pady=(8, 0))
        self.unassigned_text = tk.Text(bottom, height=6, bg=CLR_CARD, fg=CLR_INK,
                                       font=(FONT_FAMILY, 10), relief="flat", wrap="word")
        self.unassigned_text.pack(fill="x", padx=12, pady=(4, 10))

    def _on_generate_clicked(self):
        """点击『生成计划』：保存上一版计划用于对比。"""
        self._generate_plan(silent=False)

    def _generate_plan(self, silent=False):
        """执行排程并刷新计划视图。

        参数:
            silent: True 表示初始化调用（不弹提示、不覆盖上一版）
        返回:
            无
        """
        self._collect_avail_from_ui()
        if self.current_plan is not None and not silent:
            self.last_plan = self.current_plan
        result = build_schedule(self.data["tasks"], self.data["availability"],
                                self.today, rule=self.current_rule)
        self.current_plan = result
        self._draw_plan_cards(result)
        self._fill_unassigned(result)
        self._fill_review(result)
        if not silent:
            n_pending = len([t for t in self.data["tasks"] if t.get("status") != "done"])
            self.status(f"计划已生成：共排 {n_pending} 个未完成任务，"
                        f"其中 {len(result['unassigned'])} 个未能完整安排")

    def _draw_plan_cards(self, result):
        """在画布上绘制七日计划卡片（自绘卡片风格）。

        参数:
            result: build_schedule 返回值
        返回:
            无
        """
        c = self.plan_canvas
        c.delete("all")
        n = WINDOW_DAYS
        gap = 10
        margin = 4
        c.update_idletasks()
        width = max(c.winfo_width(), 900)
        card_w = (width - gap * (n - 1) - margin * 2) // n
        card_h = max(c.winfo_height() - 8, 320)

        # 高亮色块：按任务上色，便于识别拆分
        palette = ["#2F6FED", "#0EA5E9", "#16A34A", "#D97706", "#9333EA",
                   "#DB2777", "#0891B2", "#65A30D", "#DC2626", "#7C3AED"]
        task_colors = {}
        for idx, (task, _s, _r) in enumerate(result["ranked"]):
            task_colors[task["name"]] = palette[idx % len(palette)]
        done_names = {t["name"] for t in self.data["tasks"] if t.get("status") == "done"}
        for name in done_names:
            task_colors.setdefault(name, "#9CA3AF")

        for i, key in enumerate(sorted(result["plan"].keys())):
            x = margin + i * (card_w + gap)
            y = 4
            day = str_to_date(key)
            usage = result["usage"][key]
            is_today = (day == self.today)

            # 卡片背景
            c.create_rectangle(x, y, x + card_w, y + card_h, fill=CLR_CARD,
                               outline=CLR_ACCENT if is_today else CLR_LINE, width=2 if is_today else 1)
            # 日期头
            header_fill = CLR_ACCENT if is_today else CLR_ACCENT_SOFT
            header_fg = "white" if is_today else CLR_INK
            c.create_rectangle(x, y, x + card_w, y + 44, fill=header_fill, outline=header_fill)
            c.create_text(x + card_w / 2, y + 14, text=key, fill=header_fg,
                          font=(FONT_FAMILY, 10, "bold"))
            tag = " · 今天" if is_today else ""
            c.create_text(x + card_w / 2, y + 32, text=f"{weekday_cn(day)}{tag}",
                          fill=header_fg, font=(FONT_FAMILY, 9))

            # 可用/已排进度条
            bar_y = y + 54
            c.create_text(x + 8, bar_y, text=f"可用 {usage['available']}h  已排 {usage['used']}h",
                          fill=CLR_SUB, font=(FONT_FAMILY, 8), anchor="w")
            track_y = bar_y + 16
            c.create_rectangle(x + 8, track_y, x + card_w - 8, track_y + 8,
                               fill=CLR_LINE, outline=CLR_LINE)
            avail = usage["available"] if usage["available"] > 0 else 1.0
            ratio = min(1.0, usage["used"] / avail) if usage["available"] > 0 else 1.0
            fill_color = CLR_ACCENT if usage["used"] <= usage["available"] + 1e-9 else CLR_DANGER
            c.create_rectangle(x + 8, track_y, x + 8 + (card_w - 16) * ratio, track_y + 8,
                               fill=fill_color, outline=fill_color)

            # 任务块
            block_y = track_y + 18
            blocks = result["plan"][key]
            if not blocks:
                c.create_text(x + card_w / 2, block_y + 30, text="没有安排",
                              fill="#B0B7C3", font=(FONT_FAMILY, 10))
            for b in blocks:
                color = task_colors.get(b["task_name"], CLR_ACCENT)
                h = 34
                c.create_rectangle(x + 8, block_y, x + card_w - 8, block_y + h,
                                   fill=color, outline=color)
                c.create_text(x + card_w / 2, block_y + h / 2,
                              text=f"{b['task_name']}  {b['hours']:g}h",
                              fill="white", font=(FONT_FAMILY, 9, "bold"))
                block_y += h + 6

            # 底部：剩余时长
            c.create_text(x + card_w / 2, y + card_h - 16,
                          text=f"剩余 {usage['left']:g}h",
                          fill=CLR_OK if usage["left"] > 0 else CLR_SUB,
                          font=(FONT_FAMILY, 9))

    def _fill_unassigned(self, result):
        """填充『未安排任务』文本框。

        参数:
            result: build_schedule 返回值
        返回:
            无
        """
        self.unassigned_text.delete("1.0", "end")
        if not result["unassigned"]:
            self.unassigned_text.insert("end", "全部未完成任务均已完整安排，没有缺口。")
        else:
            for u in result["unassigned"]:
                self.unassigned_text.insert(
                    "end",
                    f"● {u['task_name']}（需要 {u['need']}h，已安排 {u['assigned']}h）\n   原因：{u['reason']}\n")
        for w in result["warnings"]:
            self.unassigned_text.insert("end", f"⚠ {w}\n")

    # ---------- 视图 4：优先级与调整 ----------

    def _build_review_tab(self):
        """搭建优先级与调整页：规则选择、排名表、调整说明。"""
        wrap = ttk.Frame(self.tab_review)
        wrap.pack(fill="both", expand=True, padx=12, pady=12)

        head = ttk.Frame(wrap)
        head.pack(fill="x")
        ttk.Label(head, text="优先级依据 · 规则对比 · 调整前后变化", style="Title.TLabel").pack(side="left")
        self.rule_var = tk.StringVar(value=RULE_COMPOSITE)
        for rule in ALL_RULES:
            ttk.Radiobutton(head, text=rule, value=rule, variable=self.rule_var,
                            command=self._on_rule_change).pack(side="right", padx=6)

        body = ttk.Frame(wrap)
        body.pack(fill="both", expand=True, pady=(10, 0))

        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True)
        ttk.Label(left, text="任务优先级排名（含得分依据）").pack(anchor="w")
        cols = ("rank", "name", "score", "reason")
        self.rank_table = ttk.Treeview(left, columns=cols, show="headings", selectmode="browse")
        for c, t, w in (("rank", "排名", 56), ("name", "任务名称", 150), ("score", "得分", 70), ("reason", "得分依据", 340)):
            self.rank_table.heading(c, text=t)
            self.rank_table.column(c, width=w, anchor="w" if c == "reason" else "center")
        self.rank_table.pack(fill="both", expand=True)

        right = ttk.Frame(body)
        right.pack(side="right", fill="both", expand=True, padx=(12, 0))
        btns = ttk.Frame(right)
        btns.pack(fill="x")
        ttk.Button(btns, text="重新生成计划并对比", style="Accent.TButton",
                   command=self._on_replan_compare).pack(side="left")
        ttk.Button(btns, text="查看规则对比", command=self._on_rule_compare).pack(side="left", padx=8)

        ttk.Label(right, text="调整说明 / 规则对比结果").pack(anchor="w", pady=(8, 2))
        self.diff_text = tk.Text(right, bg=CLR_CARD, fg=CLR_INK, font=(FONT_FAMILY, 10),
                                 relief="solid", bd=1, wrap="word")
        self.diff_text.pack(fill="both", expand=True)

    def _on_rule_change(self):
        """切换优先级规则后重新排程，并与上一版计划对比。"""
        self.current_rule = self.rule_var.get()
        self.log_change(f"切换优先级规则为『{self.current_rule}』")
        self._on_replan_compare()

    def _on_replan_compare(self):
        """重新生成计划，并输出与上一版的对比说明。"""
        self._generate_plan(silent=False)
        diffs = diff_plans(self.last_plan, self.current_plan)
        lines = explain_changes(diffs, self.data["change_log"])
        self.diff_text.delete("1.0", "end")
        self.diff_text.insert("end", "\n".join(lines))
        self.status("已重新排程，右侧为调整前后对比说明")

    def _on_rule_compare(self):
        """比较三种优先级规则下的任务排名差异。"""
        self._collect_avail_from_ui()
        today = self.today
        lines = ["【不同优先级规则下的任务排名对比】", ""]
        tables = {}
        for rule in ALL_RULES:
            ranked = rank_tasks(self.data["tasks"], rule, today)
            tables[rule] = ranked
            lines.append(f"◆ 规则『{rule}』排名：")
            for i, (task, score, text) in enumerate(ranked, start=1):
                lines.append(f"  {i}. {task['name']}（得分 {score}）")
                lines.append(f"     依据：{text}")
            lines.append("")
        # 差异摘要
        names_a = [t["name"] for t, _s, _r in tables[RULE_COMPOSITE]]
        names_b = [t["name"] for t, _s, _r in tables[RULE_DEADLINE]]
        if names_a == names_b:
            lines.append("摘要：综合优先与截止优先的排名一致。")
        else:
            lines.append("摘要：不同规则下排名存在差异，例如：")
            for i, (a, b) in enumerate(zip(names_a, names_b), start=1):
                if a != b:
                    lines.append(f"  第 {i} 名：综合优先为『{a}』，截止优先为『{b}』")
        lines.append("结论：规则直接影响排程先后；本工具默认使用综合优先，兼顾重要程度与紧迫度。")
        self.diff_text.delete("1.0", "end")
        self.diff_text.insert("end", "\n".join(lines))
        self.status("已生成三种规则的排名对比")

    def _fill_review(self, result):
        """刷新优先级排名表。

        参数:
            result: build_schedule 返回值
        返回:
            无
        """
        self.rank_table.delete(*self.rank_table.get_children())
        for i, (task, score, text) in enumerate(result["ranked"], start=1):
            self.rank_table.insert("", "end", values=(i, task["name"], score, text))


# ============================
# 程序入口
# ============================

def run_self_check():
    """内置快速自检：验证核心函数基本可用（完整测试见 test_study_planner.py）。

    参数:
        无
    返回:
        bool: 全部通过返回 True
    """
    today = dt.date.today()
    ok = True
    tasks = sample_tasks(today)
    avail = sample_availability("A", today)
    sch = build_schedule(tasks, avail, today)
    # 校验每天安排不超过可用
    for key, usage in sch["usage"].items():
        if usage["used"] > usage["available"] + 1e-9:
            print(f"[失败] {key} 安排 {usage['used']}h 超过可用 {usage['available']}h")
            ok = False
    if not sch["plan"]:
        print("[失败] 计划为空")
        ok = False
    empty = build_schedule([], avail, today)
    if empty["plan"] and any(empty["plan"].values()):
        print("[失败] 空任务列表应产生空计划")
        ok = False
    print("自检完成：" + ("全部通过" if ok else "存在问题"))
    return ok


def main():
    """程序入口：解析命令行参数并启动对应模式。

    参数:
        无
    返回:
        无
    """
    args = sys.argv[1:]
    if "--demo" in args:
        run_demo()
        return
    if "--test" in args:
        ok = run_self_check()
        sys.exit(0 if ok else 1)
    app = StudyPlannerApp()
    app.mainloop()


if __name__ == "__main__":
    main()
