"""Gradio App — Swiss editorial, full-width left/right layout."""

from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import logging
import math
from typing import Optional

import gradio as gr
import numpy as np
from PIL import Image

from src.labels import CLASSES, EN2ZH
from src.nutrition import estimate_calories
from src.utils import MODELS_DIR

logger = logging.getLogger(__name__)
MODEL_PATH = MODELS_DIR / "best_model.pth"

CSS = """
/* ═══ Swiss International Style ═══ */
* {
  border-radius: 0 !important;
  font-family: 'Inter', 'Noto Sans SC', 'Microsoft YaHei', sans-serif !important;
}
.gradio-container {
  max-width: 100% !important;
  margin: 0 !important;
  padding: 0 20px !important;
}
body {
  background-color: #ddd8cc !important;
  background-image:
    linear-gradient(#c8c2b4 1px, transparent 1px),
    linear-gradient(90deg, #c8c2b4 1px, transparent 1px) !important;
  background-size: 28px 28px !important;
}
footer { display: none !important; }
.wrap { overflow: visible !important; }

/* ═══ Hero ═══ */
.hero {
  background: #111111;
  color: #ffffff;
  padding: 24px 32px 20px;
  border: 3px solid #111111;
  margin-bottom: 0;
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.hero h1 {
  font-size: 1.8em;
  font-weight: 900;
  color: #ffffff;
  margin: 0 0 4px;
}
.hero .desc {
  color: #999999;
  font-size: 0.85em;
  margin: 0;
}
.hero .badge {
  background: #ffffff;
  color: #111111;
  padding: 5px 16px;
  font-size: 0.72em;
  font-weight: 800;
  letter-spacing: 1px;
  white-space: nowrap;
}

/* ═══ Full-width row ═══ */
.gradio-row {
  gap: 0 !important;
  border: 3px solid #111111;
  border-top: none;
}
.gradio-column {
  min-width: 0 !important;
}

/* ═══ Left column ═══ */
.col-left {
  background: #f7f4ed;
  padding: 20px;
  border-right: 3px solid #111111;
}
.col-right {
  background: #fafaf8;
  padding: 20px;
}

/* ═══ Block ═══ */
.blk {
  border: 2px solid #111111;
  background: #ffffff;
  margin-bottom: 14px;
}
.blk-hd {
  background: #111111;
  color: #ffffff;
  padding: 8px 14px;
  font-size: 0.74em;
  font-weight: 800;
  letter-spacing: 1.2px;
}
.blk-bd {
  padding: 14px;
}

/* ═══ Upload — proper styling ═══ */
.upload-zone {
  border: 2px dashed #888888 !important;
  background: #eeeae0 !important;
  min-height: 200px !important;
}
.upload-zone:hover {
  border-color: #111111 !important;
  background: #e5e0d4 !important;
}
/* Upload placeholder text */
.upload-zone .gradio-container,
.upload-zone [class*="placeholder"] {
  color: #777777 !important;
}

/* ═══ Button ═══ */
.btn-main {
  width: 100% !important;
  min-height: 50px !important;
  background: #111111 !important;
  color: #ffffff !important;
  border: 2px solid #111111 !important;
  font-size: 1.02em !important;
  font-weight: 800 !important;
  letter-spacing: 0.5px !important;
  margin-top: 12px !important;
  transition: all 0.15s !important;
}
.btn-main:hover {
  background: #ffffff !important;
  color: #111111 !important;
}

/* ═══ Steps ═══ */
.step {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 7px 0;
  font-size: 0.86em;
  color: #222222;
  border-bottom: 1px solid #e8e4dc;
}
.step:last-child { border-bottom: none; }
.step-n {
  width: 22px; height: 22px;
  background: #111111;
  color: #ffffff;
  display: flex; align-items: center; justify-content: center;
  font-size: 0.72em; font-weight: 800;
  flex-shrink: 0;
}

/* ═══ Confidence ═══ */
.conf {
  padding: 11px 16px;
  font-weight: 800;
  font-size: 0.93em;
  border: 2px solid #111111;
  margin-bottom: 14px;
  animation: fadeIn 0.3s ease;
}
.conf-ok  { background: #b9dbb9; color: #1b5e20; }
.conf-low { background: #ffe082; color: #e65100; }

/* ═══ Prediction ═══ */
.pred {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 10px 0;
  border-bottom: 1px solid #e0ddd4;
  animation: slideR 0.35s ease-out both;
}
.pred:last-child { border-bottom: none; }
.pred:nth-child(1) { animation-delay: 0.06s; }
.pred:nth-child(2) { animation-delay: 0.14s; }
.pred:nth-child(3) { animation-delay: 0.22s; }
.pred-rk {
  width: 28px; height: 28px;
  display: flex; align-items: center; justify-content: center;
  font-size: 0.76em; font-weight: 900;
  color: #ffffff;
  flex-shrink: 0;
}
.rk1 { background: #111111; }
.rk2 { background: #555555; }
.rk3 { background: #999999; }
.pred-info { flex: 1; }
.pred-name {
  font-weight: 700;
  color: #111111;
  font-size: 0.93em;
  margin-bottom: 4px;
}
.pred-trk { height: 5px; background: #e0ddd4; }
.pred-fl {
  height: 5px;
  transform-origin: left;
  animation: grow 0.5s ease-out both;
}
.fl1 { background: #111111; }
.fl2 { background: #555555; }
.fl3 { background: #999999; }
.pred-pct {
  font-weight: 800;
  font-size: 1.02em;
  color: #111111;
  min-width: 50px;
  text-align: right;
  font-variant-numeric: tabular-nums;
}

/* ═══ Macro table ═══ */
.mtbl {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  border: 2px solid #111111;
  margin: 12px 0;
}
.mtd {
  padding: 13px 6px;
  text-align: center;
  border-right: 1px solid #cccccc;
}
.mtd:last-child { border-right: none; }
.mtd:nth-child(even) { background: #f0ede4; }
.mv {
  font-size: 1.35em;
  font-weight: 900;
  color: #111111;
  line-height: 1.1;
}
.ml {
  font-size: 0.68em;
  color: #666666;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.8px;
  margin-top: 3px;
}

/* ═══ Ratio ═══ */
.rbar {
  display: flex;
  height: 8px;
  margin: 10px 0 4px;
  border: 1px solid #111111;
}
.rbar > div {
  height: 100%;
  transform-origin: left;
  animation: grow 0.4s ease-out both;
}
.rp { background: #111111; animation-delay: 0.35s; }
.rf { background: #888888; animation-delay: 0.42s; }
.rc { background: #cccccc; animation-delay: 0.49s; }
.rleg {
  display: flex;
  gap: 16px;
  font-size: 0.73em;
  color: #555555;
  font-weight: 700;
  margin-bottom: 8px;
}

/* ═══ Tags ═══ */
.tgs {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  margin: 8px 0;
}
.tgs span {
  padding: 3px 11px;
  font-size: 0.72em;
  font-weight: 700;
  border: 1px solid #111111;
  color: #111111;
  background: #ffffff;
}

/* ═══ Daily ═══ */
.dly {
  display: flex;
  align-items: center;
  gap: 14px;
  border: 2px solid #111111;
  padding: 13px 14px;
  margin: 10px 0;
  background: #ffffff;
}
.dl { font-size: 0.71em; color: #666666; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px; }
.dv { font-size: 1.25em; font-weight: 900; color: #111111; }
.ds { font-size: 0.73em; color: #666666; }

/* ═══ Notice ═══ */
.ntc {
  padding: 10px 14px;
  font-size: 0.84em;
  margin: 8px 0;
  line-height: 1.65;
  border-left: 4px solid;
}
.n-warn { background: #fff3e0; color: #e65100; border-color: #ef6c00; }
.n-tip  { background: #e8f5e9; color: #2e7d32; border-color: #43a047; }

/* ═══ Empty ═══ */
.emp {
  text-align: center;
  padding: 48px 16px;
  animation: fadeIn 0.35s ease;
}
.emp-ic { font-size: 2.6em; display: block; margin-bottom: 12px; color: #bbbbbb; }
.emp-tt { font-size: 1em; font-weight: 700; color: #666666; }
.emp-hh { font-size: 0.84em; color: #999999; margin-top: 4px; }

/* ═══ Result card ═══ */
.res {
  border: 2px solid #111111;
  background: #ffffff;
  margin-bottom: 14px;
  animation: fadeUp 0.35s ease-out both;
}
.res-hd {
  background: #111111;
  color: #ffffff;
  padding: 9px 14px;
  font-size: 0.74em;
  font-weight: 800;
  letter-spacing: 1px;
}
.res-bd {
  padding: 14px;
}

/* ═══ Grad-CAM ═══ */
.cam {
  border: 2px solid #111111;
  padding: 5px;
  background: #ffffff;
}
.cam img { display: block; width: 100%; }

/* ═══ Footer ═══ */
.ftr {
  background: #111111;
  color: #888888;
  padding: 14px 32px;
  font-size: 0.75em;
  text-align: center;
  border: 3px solid #111111;
  border-top: none;
  line-height: 1.8;
}

/* ═══ Animations ═══ */
@keyframes fadeUp {
  from { opacity: 0; transform: translateY(12px); }
  to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeIn {
  from { opacity: 0; }
  to   { opacity: 1; }
}
@keyframes slideR {
  from { opacity: 0; transform: translateX(12px); }
  to   { opacity: 1; transform: translateX(0); }
}
@keyframes grow {
  from { transform: scaleX(0); }
  to   { transform: scaleX(1); }
}

/* ═══ Full-width force ═══ */
.gradio-container .gradio-row {
  width: 100% !important;
}
.gradio-container .gradio-column {
  flex: 1 1 0 !important;
}
"""


# ────────── helpers ──────────

def _meal(kcal):
    if kcal < 150: return "零食"
    if kcal < 350: return "轻食"
    if kcal < 550: return "正餐"
    if kcal < 800: return "丰盛"
    return "高热量"

def _daily(kcal):
    return round(kcal / 2000 * 100, 1)

def _ex(kcal):
    return f"步行 {int(kcal/4)} 分钟 · 跑步 {int(kcal/10)} 分钟"

def _ratio(p, f, c):
    t = p*4 + f*9 + c*4
    if t <= 0: return {"p":0,"f":0,"c":0}
    return {"p":round(p*4/t*100),"f":round(f*9/t*100),"c":round(c*4/t*100)}

def _tags(nut):
    t = []
    p,f,c,k = nut["protein_g"],nut["fat_g"],nut["carbs_g"],nut["kcal_per_100g"]
    if p >= 20: t.append("高蛋白")
    if f <= 5: t.append("低脂")
    if c <= 10: t.append("低碳水")
    if k <= 150: t.append("低热量")
    elif k >= 350: t.append("高热量")
    if not t: t.append("营养均衡")
    return t[:3]


def _top3_html(top3):
    rows = []
    for i, (zh, prob) in enumerate(top3[:3]):
        w = max(3, int(prob * 100))
        rows.append(
            f'<div class="pred">'
            f'<div class="pred-rk rk{i+1}">{i+1}</div>'
            f'<div class="pred-info">'
            f'<div class="pred-name">{zh}</div>'
            f'<div class="pred-trk"><div class="pred-fl fl{i+1}" style="width:{w}%"></div></div>'
            f'</div>'
            f'<div class="pred-pct">{prob:.1%}</div>'
            f'</div>'
        )
    return "".join(rows)


def _nutrition_html(nut, serving_g):
    meal = _meal(nut["total_kcal"])
    dpct = _daily(nut["total_kcal"])
    ex = _ex(nut["total_kcal"])
    r = _ratio(nut["protein_g"], nut["fat_g"], nut["carbs_g"])
    tags = _tags(nut)
    tags_h = "".join(f'<span>{t}</span>' for t in tags)
    circ = 2 * math.pi * 26
    dash = min(dpct, 100) / 100 * circ

    return (
        '<div class="res" style="animation-delay:.25s">'
        f'<div class="res-hd">营养分析 · {meal}</div>'
        '<div class="res-bd">'
        f'<div style="margin-bottom:6px;font-size:.9em;color:#333">'
        f'<b style="color:#111;font-size:1.12em">{nut["zh_name"]}</b>'
        f' · {nut["serving_desc"]} · <b>{serving_g:.0f}g</b>'
        f' · 每100g <b>{nut["kcal_per_100g"]:.0f}</b> kcal</div>'
        f'<div class="tgs">{tags_h}</div>'
        '<div class="mtbl">'
        f'<div class="mtd"><div class="mv">{nut["total_kcal"]:.0f}</div><div class="ml">热量</div></div>'
        f'<div class="mtd"><div class="mv">{nut["protein_g"]:.1f}g</div><div class="ml">蛋白</div></div>'
        f'<div class="mtd"><div class="mv">{nut["fat_g"]:.1f}g</div><div class="ml">脂肪</div></div>'
        f'<div class="mtd"><div class="mv">{nut["carbs_g"]:.1f}g</div><div class="ml">碳水</div></div>'
        '</div>'
        '<div class="rbar">'
        f'<div class="rp" style="width:{r["p"]}%"></div>'
        f'<div class="rf" style="width:{r["f"]}%"></div>'
        f'<div class="rc" style="width:{r["c"]}%"></div>'
        '</div>'
        f'<div class="rleg">'
        f'<span>■ 蛋白 {r["p"]}%</span>'
        f'<span>■ 脂肪 {r["f"]}%</span>'
        f'<span>■ 碳水 {r["c"]}%</span>'
        '</div>'
        '<div class="dly">'
        f'<svg width="52" height="52" viewBox="0 0 52 52">'
        f'<circle cx="26" cy="26" r="22" fill="none" stroke="#d0d0d0" stroke-width="5"/>'
        f'<circle cx="26" cy="26" r="22" fill="none" stroke="#111111" stroke-width="5" stroke-dasharray="{dash:.1f} {circ:.1f}" stroke-linecap="round" transform="rotate(-90 26 26)"/>'
        f'</svg>'
        f'<div><div class="dl">占日推荐 2000 kcal</div>'
        f'<div class="dv">{dpct}%</div>'
        f'<div class="ds">{ex}</div></div></div>'
        f'<div class="ntc n-tip">💡 {nut["health_tip"]}</div>'
        '</div></div>'
    )


def _result_html(result, serving_g):
    conf = result["confidence"]
    if result["low_confidence"]:
        chip = f'<div class="conf conf-low">⚠ 置信度 {conf:.1%} · 建议核实类别</div>'
    else:
        chip = f'<div class="conf conf-ok">✓ 置信度 {conf:.1%}</div>'
    return (
        f'{chip}'
        '<div class="res" style="animation-delay:.1s">'
        '<div class="res-hd">识别结果 Top-3</div>'
        '<div class="res-bd">'
        f'{_top3_html(result["top3"])}'
        '</div></div>'
        f'{_nutrition_html(result["nutrition"], serving_g)}'
    )


# ────────── callbacks ──────────

def recognize(image):
    if image is None:
        return (
            '<div class="emp"><span class="emp-ic">◧</span>'
            '<div class="emp-tt">等待上传图片</div>'
            '<div class="emp-hh">在左侧上传照片后点击「识别并估算」</div></div>',
            None,
        )
    try:
        from src.gradcam import estimate_portion_from_image, generate_gradcam
        from src.predict import predict_and_estimate, preload_model
        preload_model()
        portion_g, area_ratio = estimate_portion_from_image(image)
        result = predict_and_estimate(image, serving_g=portion_g)
        html = _result_html(result, portion_g)
        cam_img = None
        try:
            from src.utils import OUTPUTS_DIR
            generate_gradcam(image, output_path=OUTPUTS_DIR / "gradcam.png")
            p = OUTPUTS_DIR / "gradcam.png"
            if p.exists():
                cam_img = np.array(Image.open(p))
        except Exception:
            pass
        return html, cam_img
    except FileNotFoundError as exc:
        return f'<div class="ntc n-warn">⚠ {exc}</div>', None
    except Exception as exc:
        logger.exception("Recognition failed")
        return f'<div class="ntc n-warn">⚠ 识别失败：{exc}</div>', None


# ────────── app ──────────

def build_app():
    from src.predict import preload_model
    ready = preload_model()
    badge = "READY" if ready else "OFFLINE"

    with gr.Blocks(title="食物识别与卡路里预估") as demo:
        # ── Hero ──
        gr.HTML(
            '<div class="hero">'
            '<div>'
            '<h1>食物识别与卡路里预估</h1>'
            f'<div class="desc">{len(CLASSES)} 种食物 · 自动份量估算 · 营养分析 · 本地推理</div>'
            '</div>'
            f'<div class="badge">{badge}</div>'
            '</div>'
        )

        # ── Left-right layout ──
        with gr.Row(elem_classes=["main-row"]):
            # ── Left ──
            with gr.Column(scale=1, elem_classes=["col-left"]):
                gr.HTML('<div class="blk-hd">📤 上传图片</div>')
                input_image = gr.Image(
                    type="numpy",
                    height=300,
                    show_label=False,
                    elem_classes=["upload-zone"],
                )
                btn_go = gr.Button(
                    "🔍 识别并估算",
                    variant="primary",
                    elem_classes=["btn-main"],
                )

                gr.HTML(
                    '<div class="blk" style="margin-top:16px">'
                    '<div class="blk-hd">操作说明</div>'
                    '<div class="blk-bd">'
                    '<div class="step"><span class="step-n">1</span>上传一张食物照片</div>'
                    '<div class="step"><span class="step-n">2</span>点击「识别并估算」按钮</div>'
                    '<div class="step"><span class="step-n">3</span>查看识别结果与营养分析</div>'
                    '<div class="step"><span class="step-n">4</span>食物份量将自动估算</div>'
                    '</div></div>'
                )

            # ── Right ──
            with gr.Column(scale=2, elem_classes=["col-right"]):
                output_main = gr.HTML(
                    '<div class="emp"><span class="emp-ic">◧</span>'
                    '<div class="emp-tt">结果展示区</div>'
                    '<div class="emp-hh">上传图片后自动显示</div></div>'
                )
                output_gradcam = gr.Image(
                    label="Grad-CAM 热力图",
                    type="numpy",
                    height=260,
                    elem_classes=["cam"],
                )

        # ── Footer ──
        gr.HTML(
            '<div class="ftr">营养数据为近似估算 · 不构成医疗建议 · 本地推理不上传图片</div>'
        )

        btn_go.click(
            fn=recognize,
            inputs=[input_image],
            outputs=[output_main, output_gradcam],
        )

    return demo


def main():
    logging.basicConfig(level=logging.INFO)
    demo = build_app()
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False, show_error=True, css=CSS)


if __name__ == "__main__":
    main()
