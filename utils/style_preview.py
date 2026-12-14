"""Read-only, local views. Deliberately never serialize backend settings."""
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (QDialog, QDialogButtonBox, QLabel, QListWidget,
                             QPlainTextEdit, QSplitter, QTabWidget, QVBoxLayout, QWidget)

from utils.style_reference import STYLE_SAMPLES


def official_stages(plan):
    seed = plan["seedream"]
    stages = [dict(title="Seedream 首图", model=seed["settings"].get("model"),
                   prompt=seed["prompt"], paths=seed["images"], record=seed["style_record"])]
    if "gemini" in plan:
        stages.append(dict(title="Gemini 重画", model=plan["model"], prompt=plan["prompt"],
                           paths=plan["references"], record=plan["style_record"], pending_head=True))
    return stages


def preview_page(title, prompt, paths, record=None, model="", pending_head=False,
                 instructions="", post="", task=""):
    record = record or {}
    page = QWidget()
    layout = QVBoxLayout(page)
    tasks = {"text": "文字生图 · 正文决定角色", "material": "按正文分配素材用途",
             "edit": "编辑 · 保留底图未指定修改的内容"}
    sample = record.get("sample")
    parts = [model or record.get("model"), record.get("style_name"),
             tasks.get(record.get("task") or task), STYLE_SAMPLES.get(sample), record.get("candidate")]
    label = QLabel("  ·  ".join(str(p) for p in parts if p))
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    layout.addWidget(label)
    roles = {"style_full": "画风全图", "style_detail": "画风局部", "content": "素材", "base_image": "底图"}
    roles["style_supplement"] = "补充画风作品"
    details = {"face_eyes": "脸眼", "hair": "头发", "material": "材质"}
    split = QSplitter()
    left = QWidget()
    column = QVBoxLayout(left)
    listing = QListWidget()
    column.addWidget(listing)
    image = QLabel()
    image.setAlignment(Qt.AlignmentFlag.AlignCenter)
    column.addWidget(image)
    refs = record.get("references") or []
    for i, path in enumerate(paths):
        ref = refs[i] if i < len(refs) else {}
        role = roles.get(ref.get("role"), "素材")
        if ref.get("detail"):
            role += " · " + details.get(ref["detail"], ref["detail"])
        if ref.get("grayscale"):
            role += "（灰度）"
        listing.addItem(f"{i+1}. {role}  {Path(path).name}")
        listing.item(i).setToolTip(str(path))
    if pending_head:
        listing.addItem(f"{len(paths)+1}. 首图头脸（生成后框选）")

    def select(index):
        image.clear()
        if 0 <= index < len(paths):
            pix = QPixmap(str(paths[index]))
            if not pix.isNull():
                image.setPixmap(pix.scaled(280, 300, Qt.AspectRatioMode.KeepAspectRatio,
                                           Qt.TransformationMode.SmoothTransformation))
            else:
                image.setText("图片无法读取")

    listing.currentRowChanged.connect(select)
    listing.setCurrentRow(0)
    if paths or pending_head:
        split.addWidget(left)
    else:
        label.setText(label.text() + "  ·  无附件")
    editor = QPlainTextEdit()
    editor.setReadOnly(True)
    text = "\n\n".join(v for v in [instructions, prompt, post] if v)
    editor.setPlainText(text)
    split.addWidget(editor)
    split.setSizes([300, 570])
    layout.addWidget(split)
    layout.addWidget(QLabel(f"提示词 {len(text)} 字符 · 仅预览本次组装，未发送"))
    return page


def show_preview(parent, *stages):
    dialog = QDialog(parent)
    dialog.setWindowTitle("请求预览")
    dialog.resize(920, 590)
    layout = QVBoxLayout(dialog)
    tabs = QTabWidget()
    for stage in stages:
        tabs.addTab(preview_page(**stage), stage["title"])
    layout.addWidget(tabs)
    close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
    close.rejected.connect(dialog.reject)
    layout.addWidget(close)
    dialog.exec()
    dialog.deleteLater()
