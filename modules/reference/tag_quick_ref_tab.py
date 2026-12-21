# -*- coding: utf-8 -*-
"""
tag 速查组件（资料 Tab 项）
========================
将自定义 booru 标签组数据（如 Danbooru wiki 的 Tag Group:Sexual Positions）
固化为 JSON 数据文件，本组件提供本地速查：
- 树状展示分组层级（跨库 / 体位 / 行为 / 道具 / 禁忌主题 / 素材集合）
- 支持按 英文 tag / 中文翻译 / 说明 / 别名 实时过滤，可切「全部数据源」跨库搜索
- 右侧详情面板展示中文翻译、说明、别名、分级、相关条目、来源与图片预览
- 一键复制标签（用于拼 prompt）、一键打开 Danbooru Wiki 来源页

默认读取 image-maker-reference 与 image-maker-clothes 两个子模块
（若不存在则回退到旧的 modules/reference/data）。
"""

import os
import json
import html
from pathlib import Path

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLineEdit, QComboBox, QLabel,
    QPushButton, QTreeWidget, QTreeWidgetItem, QTextBrowser, QSplitter,
    QApplication,
)

MODULE_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SUBMODULE_DATA_DIR = os.path.join(REPO_ROOT, "submodules", "image-maker-reference", "datasets")


def default_data_dir():
    env = os.environ.get("IMAGE_MAKER_REFERENCE_DATASETS")
    if env and os.path.isdir(env):
        return env
    if os.path.isdir(SUBMODULE_DATA_DIR):
        return SUBMODULE_DATA_DIR
    return MODULE_DATA_DIR


DATA_DIR = default_data_dir()


class TagQuickRefWidget(QWidget):
    """基于本地 JSON 数据文件的 booru 标签速查组件。"""

    def __init__(self, data_dir=None, parent=None):
        super().__init__(parent)
        self.data_dir = data_dir or DATA_DIR
        self.data_dirs = [Path(self.data_dir)]
        if not data_dir and not os.environ.get("IMAGE_MAKER_REFERENCE_DATASETS"):
            clothes = Path(REPO_ROOT) / "submodules/image-maker-clothes/datasets"
            if clothes.is_dir():
                self.data_dirs.append(clothes)
        # 数据集目录是 <repo>/datasets 时，媒体路径相对于 <repo> 根目录
        self.media_base = os.path.dirname(os.path.abspath(self.data_dir))
        self.datasets = []          # 加载的每个 JSON 数据集 dict
        self._current_data = None
        self._current_node = None
        self._total_tags = 0
        self.init_ui()
        self.reload_datasets()

    # ------------------------------------------------------------------ UI
    def init_ui(self):
        layout = QVBoxLayout()
        layout.setContentsMargins(8, 8, 8, 8)

        # 顶部：数据源选择 + 搜索
        top_row = QHBoxLayout()
        top_row.addWidget(QLabel("数据源:"))
        self.dataset_combo = QComboBox()
        self.dataset_combo.currentIndexChanged.connect(self.on_dataset_changed)
        top_row.addWidget(self.dataset_combo, stretch=1)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText(
            "搜索: 英文 tag / 中文翻译 / 说明 / 别名（如: cowgirl / 骑乘 / 禁忌）"
        )
        self.search_input.setClearButtonEnabled(True)
        self.search_input.textChanged.connect(self.apply_filter)
        top_row.addWidget(self.search_input, stretch=2)

        self.reload_btn = QPushButton("重新加载")
        self.reload_btn.setToolTip("重新从 JSON 数据文件加载（可手动编辑 data/*.json 后刷新）")
        self.reload_btn.clicked.connect(self.reload_datasets)
        top_row.addWidget(self.reload_btn)
        layout.addLayout(top_row)

        # 中部：左侧树 + 右侧详情
        splitter = QSplitter(Qt.Orientation.Horizontal)

        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setColumnCount(1)
        self.tree.itemSelectionChanged.connect(self.on_selection_changed)
        self.tree.itemDoubleClicked.connect(self.copy_current_tag)
        splitter.addWidget(self.tree)

        detail_widget = QWidget()
        detail_layout = QVBoxLayout()
        detail_layout.setContentsMargins(0, 0, 0, 0)

        btn_row = QHBoxLayout()
        self.copy_btn = QPushButton("复制标签")
        self.copy_btn.setToolTip("复制选中标签（多个标签时以英文逗号分隔），用于拼 prompt")
        self.copy_btn.clicked.connect(self.copy_current_tag)
        self.wiki_btn = QPushButton("打开来源 Wiki")
        self.wiki_btn.setToolTip("在浏览器中打开该标签对应的 Danbooru Wiki 页面")
        self.wiki_btn.clicked.connect(self.open_wiki_page)
        self.copy_btn.setEnabled(False)
        self.wiki_btn.setEnabled(False)
        btn_row.addWidget(self.copy_btn)
        btn_row.addWidget(self.wiki_btn)
        btn_row.addStretch()
        detail_layout.addLayout(btn_row)

        self.detail_browser = QTextBrowser()
        self.detail_browser.setOpenExternalLinks(True)
        self.detail_browser.setMinimumWidth(360)
        detail_layout.addWidget(self.detail_browser, stretch=1)
        detail_widget.setLayout(detail_layout)
        splitter.addWidget(detail_widget)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, stretch=1)

        # 底部状态
        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: gray;")
        layout.addWidget(self.status_label)

        self.setLayout(layout)
        self.show_hint()

    # ------------------------------------------------------------- 数据加载
    @staticmethod
    def _resolve_media(node, base):
        if isinstance(node, list):
            for child in node:
                TagQuickRefWidget._resolve_media(child, base)
        elif isinstance(node, dict):
            media = node.get("media") or []
            for i, item in enumerate(media):
                if isinstance(item, str) and item:
                    media[i] = str(base / item)
                elif isinstance(item, dict) and item.get("path"):
                    item["path"] = str(base / item["path"])
            for key in ("groups", "items", "children"):
                TagQuickRefWidget._resolve_media(node.get(key), base)

    def reload_datasets(self):
        """扫描 data 目录下所有含 groups 的 *.json，作为独立数据源加入下拉框。"""
        self.datasets = []
        current_title = self.dataset_combo.currentData()
        self.dataset_combo.blockSignals(True)
        self.dataset_combo.clear()
        self.dataset_combo.addItem("全部数据源（跨库搜索）", "__all__")
        json_files = []
        for folder in self.data_dirs:
            registry = folder / "library.json"
            if registry.is_file():
                entries = json.loads(registry.read_text(encoding="utf8"))["datasets"]
                json_files.extend((folder / d["file"], folder.parent) for d in entries)
            else:
                json_files.extend((p, folder.parent) for p in sorted(folder.glob("*.json")))
        select_index = 0
        for path, base in json_files:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as e:
                print(f"[tag速查] 加载数据文件失败 {path}: {e}")
                continue
            if not isinstance(data, dict) or not isinstance(data.get("groups"), list):
                continue
            data["_file_path"] = str(path)
            if base.resolve() != Path(self.media_base).resolve():
                self._resolve_media(data, base)
            self.datasets.append(data)
            title = data.get("title", os.path.basename(path))
            label = f"{data.get('title_zh', title)} ({title})"
            self.dataset_combo.addItem(label, title)
            if current_title == title:
                select_index = self.dataset_combo.count() - 1
        if self.datasets:
            if current_title in (None, "__all__"):
                select_index = 0
            select_index = max(0, min(select_index, self.dataset_combo.count() - 1))
            self.dataset_combo.setCurrentIndex(select_index)
            self.dataset_combo.blockSignals(False)
            self.on_dataset_changed(select_index)
        else:
            self.dataset_combo.blockSignals(False)
            self._current_data = None
            self.tree.clear()
            self.status_label.setText("未找到数据文件: " + str(self.data_dir))
            self.show_hint()

    def _dataset_by_key(self, key):
        for d in self.datasets:
            if d.get("title", os.path.basename(d.get("_file_path", ""))) == key:
                return d
        return None

    def on_dataset_changed(self, index):
        if index < 0:
            self._current_data = None
            return
        key = self.dataset_combo.itemData(index)
        if key == "__all__" or key is None:
            self._current_data = None
            self.build_tree_all()
            self.apply_filter()
            if self.tree.topLevelItemCount():
                self.tree.setCurrentItem(self.tree.topLevelItem(0))
            return
        data = self._dataset_by_key(key)
        if data is None and 0 <= index - 1 < len(self.datasets):
            data = self.datasets[index - 1]
        if data is None:
            self._current_data = None
            return
        self._current_data = data
        self.build_tree()
        self.apply_filter()
        if self.tree.topLevelItemCount():
            self.tree.setCurrentItem(self.tree.topLevelItem(0))

    # ------------------------------------------------------------- 树构建
    def build_tree(self):
        self.tree.clear()
        self._total_tags = 0
        data = self._current_data
        if not data:
            self.show_hint()
            return
        for group in data.get("groups", []):
            group_item = QTreeWidgetItem([f"{group.get('name', '')} — {group.get('zh', '')}"])
            group_item.setData(0, Qt.ItemDataRole.UserRole, {
                "type": "group",
                "title": group.get("name", ""),
                "zh": group.get("zh", ""),
            })
            for node in group.get("items", []):
                self._add_node(group_item, node)
            self.tree.addTopLevelItem(group_item)
            group_item.setExpanded(True)
        self.status_label.setText(
            f"共 {self._total_tags} 个标签 · {len(data.get('groups', []))} 个分组 · 来源: {data.get('source_url', '')}"
        )

    def build_tree_all(self):
        """把所有数据集合并到一棵树：数据集 → 分组 → 节点。"""
        self.tree.clear()
        self._total_tags = 0
        for data in self.datasets:
            ds_item = QTreeWidgetItem([
                f"{data.get('title_zh', data.get('title', ''))} — {data.get('title', '')}"
            ])
            ds_item.setData(0, Qt.ItemDataRole.UserRole, {
                "type": "dataset",
                "title": data.get("title", ""),
                "zh": data.get("title_zh", ""),
                "desc": data.get("description_zh", ""),
            })
            for group in data.get("groups", []):
                group_item = QTreeWidgetItem([f"{group.get('name', '')} — {group.get('zh', '')}"])
                group_item.setData(0, Qt.ItemDataRole.UserRole, {
                    "type": "group",
                    "title": group.get("name", ""),
                    "zh": group.get("zh", ""),
                })
                for node in group.get("items", []):
                    self._add_node(group_item, node)
                ds_item.addChild(group_item)
            self.tree.addTopLevelItem(ds_item)
            ds_item.setExpanded(True)
        self.status_label.setText(
            f"全部数据源：共 {self._total_tags} 个标签 · {len(self.datasets)} 个数据集 · 目录: {', '.join(map(str, self.data_dirs))}"
        )

    def _add_node(self, parent_item, node):
        node_type = node.get("type", "tag")
        if node_type == "link":
            label = f"{node.get('title', '')} — {node.get('zh', '')}"
        else:
            tags = node.get("tags") or ([node["tag"]] if node.get("tag") else [])
            if tags:
                tag_text = " / ".join(tags)
            else:
                # 无 tag 的纯分类标题节点（wiki 里的 “bisexual”“temperature play”等小标题）
                tag_text = str(node.get("title") or node.get("label") or "")
            label = f"{tag_text} — {node.get('zh', '')}" if tag_text else str(node.get("zh", ""))
            self._total_tags += len(tags)
        item = QTreeWidgetItem([label])
        item.setData(0, Qt.ItemDataRole.UserRole, node)
        item.setToolTip(0, f"{label}\n双击复制标签")
        parent_item.addChild(item)
        for child in node.get("children", []):
            self._add_node(item, child)

    # ------------------------------------------------------------- 过滤
    def _node_matches(self, node, keyword):
        if not node:
            return False
        if node.get("type") == "link":
            parts = [node.get("title", ""), node.get("zh", ""), node.get("url", "")]
        else:
            parts = list(node.get("tags") or [])
            if not parts and node.get("tag"):
                parts = [node["tag"]]
            if node.get("type") in ("group_label", "group", "dataset"):
                parts.append(str(node.get("title") or node.get("label") or ""))
            parts += [
                node.get("zh", ""), node.get("desc", ""), node.get("kind", ""),
                node.get("rating", ""), node.get("intensity", ""),
                node.get("composition", ""),
            ] + list(node.get("aliases") or []) + list(node.get("prompt_tags") or [])
        text = " ".join(str(p) for p in parts).lower()
        return keyword in text

    def apply_filter(self):
        keyword = self.search_input.text().strip().lower()

        def walk(item):
            node = item.data(0, Qt.ItemDataRole.UserRole)
            self_ok = bool(keyword) and self._node_matches(node, keyword)
            child_visible = False
            for i in range(item.childCount()):
                if walk(item.child(i)):
                    child_visible = True
            visible = (not keyword) or self_ok or child_visible
            item.setHidden(not visible)
            return visible

        for i in range(self.tree.topLevelItemCount()):
            walk(self.tree.topLevelItem(i))

        if keyword:
            self.tree.expandAll()
        else:
            self.tree.collapseAll()
            for i in range(self.tree.topLevelItemCount()):
                self.tree.topLevelItem(i).setExpanded(True)

    # ------------------------------------------------------------- 详情
    def selected_node(self):
        items = self.tree.selectedItems()
        if not items:
            return None
        return items[0].data(0, Qt.ItemDataRole.UserRole)

    def on_selection_changed(self):
        node = self.selected_node()
        self._current_node = node
        node_type = (node or {}).get("type", "tag")
        has_tags = bool(node) and bool(node.get("tags") or node.get("tag"))
        self.copy_btn.setEnabled(
            bool(node) and node_type not in ("link", "group_label", "group", "dataset") and has_tags
        )
        self.wiki_btn.setEnabled(bool(node) and (node_type == "link" or has_tags))
        self.render_detail(node)

    def _media_html(self, media):
        parts = []
        for m in media or []:
            if isinstance(m, str):
                path, caption = m, ""
            elif isinstance(m, dict):
                path, caption = m.get("path", ""), m.get("caption", "")
            else:
                continue
            if not path:
                continue
            abs_path = os.path.normpath(os.path.join(self.media_base, path.replace("/", os.sep)))
            if os.path.exists(abs_path):
                try:
                    uri = Path(abs_path).resolve().as_uri()
                    parts.append(
                        f"<div style='margin:6px 0'><img src='{html.escape(uri)}' width='220'>"
                        f"<br><span style='color:gray'>{html.escape(str(caption or path))}</span></div>"
                    )
                except Exception:
                    parts.append(f"<p>{html.escape(path)}</p>")
            else:
                parts.append(
                    f"<p style='color:gray'>图片未解包：{html.escape(path)}"
                    "（运行 tools/unpack_media.py 并用 PASSWORD.txt 中的密码解包）</p>"
                )
        return "".join(parts)

    def render_detail(self, node):
        if not node:
            self.show_hint()
            return
        ntype = node.get("type", "tag")
        if ntype == "link":
            title = html.escape(str(node.get("title", "")))
            zh = html.escape(str(node.get("zh", "")))
            url = html.escape(str(node.get("url", "")))
            self.detail_browser.setHtml(
                f"<h2>{title}</h2>"
                f"<p><b>资料分组:</b> {zh}</p>"
                f"<p><b>地址:</b> <a href='{url}'>{url}</a></p>"
                f"<p style='color:gray'>点击上方链接可在浏览器打开对应分组页面。</p>"
            )
            return

        if ntype in ("group_label", "group", "dataset"):
            title = html.escape(str(node.get("title") or node.get("label") or ""))
            zh = html.escape(str(node.get("zh", "")))
            desc = html.escape(str(node.get("desc", ""))).replace("\n", "<br>")
            parts = [f"<h2>{title}</h2>"]
            if zh:
                parts.append(f"<p><b>中文翻译:</b> {zh}</p>")
            if desc:
                parts.append(f"<p><b>说明:</b> {desc}</p>")
            parts.append(
                "<p style='color:gray'>这是分类节点，下面的条目归在它下面；"
                "搜索会同时匹配其子条目。</p>"
            )
            self.detail_browser.setHtml("".join(parts))
            return

        tags = node.get("tags") or ([node["tag"]] if node.get("tag") else [])
        tag_html = "<br>".join(html.escape(str(t)) for t in tags)
        zh = html.escape(str(node.get("zh", "")))
        desc = html.escape(str(node.get("desc", ""))).replace("\n", "<br>")
        aliases = node.get("aliases") or []
        aliases_html = html.escape("、".join(str(a) for a in aliases)) if aliases else "<span style='color:gray'>无</span>"

        path = []
        items = self.tree.selectedItems()
        if items:
            cur = items[0].parent()
            while cur is not None:
                path.insert(0, cur.text(0))
                cur = cur.parent()
        path_html = " → ".join(html.escape(p) for p in path) if path else ""

        wiki_url = ""
        primary = tags[0] if tags else ""
        if primary:
            from urllib.parse import quote
            wiki_url = "https://danbooru.donmai.us/wiki_pages/" + quote(str(primary).replace(" ", "_"))

        parts = [f"<h2>{tag_html}</h2>"]
        meta = []
        if node.get("kind"):
            meta.append(f"<b>类型:</b> {html.escape(str(node.get('kind')))}")
        if node.get("rating"):
            meta.append(f"<b>分级:</b> {html.escape(str(node.get('rating')))}")
        if node.get("intensity"):
            meta.append(f"<b>强度:</b> {html.escape(str(node.get('intensity')))}")
        if meta:
            parts.append("<p>" + " · ".join(meta) + "</p>")
        parts.append(f"<p><b>中文翻译:</b> {zh}</p>")
        if desc:
            parts.append(f"<p><b>说明:</b> {desc}</p>")
        if node.get("composition"):
            parts.append(
                f"<p><b>画面要点:</b> {html.escape(str(node.get('composition'))).replace(chr(10), '<br>')}</p>"
            )
        parts.append(f"<p><b>别名:</b> {aliases_html}</p>")
        if node.get("prompt_tags"):
            parts.append(
                "<p><b>提示词标签:</b> "
                + html.escape(", ".join(str(t) for t in node.get("prompt_tags")))
                + "</p>"
            )
        if node.get("related"):
            parts.append(
                "<p><b>相关条目:</b> "
                + html.escape(", ".join(str(t) for t in node.get("related")))
                + "</p>"
            )
        if path_html:
            parts.append(f"<p><b>所属分类:</b> {path_html}</p>")
        media_html = self._media_html(node.get("media"))
        if media_html:
            parts.append(f"<hr><p><b>参考图片:</b></p>{media_html}")
        if node.get("sources"):
            src_items = []
            for s in node.get("sources"):
                if isinstance(s, dict):
                    u = s.get("url") or ""
                    label = s.get("account") or s.get("title") or u or str(s)
                    if u:
                        src_items.append(f"<a href='{html.escape(u)}'>{html.escape(str(label))}</a>")
                    else:
                        src_items.append(html.escape(str(label)))
                else:
                    src_items.append(html.escape(str(s)))
            parts.append("<p><b>来源:</b> " + "；".join(src_items) + "</p>")
        if wiki_url:
            parts.append(f"<p><b>Wiki 页面:</b> <a href='{wiki_url}'>{wiki_url}</a></p>")
        parts.append(
            "<p style='color:gray'>可点击左上方「复制标签」把标签复制到剪贴板，用于拼接生图提示词。</p>"
        )
        self.detail_browser.setHtml("".join(parts))

    def show_hint(self):
        self.detail_browser.setHtml(
            "<p style='color:gray'>请在左侧选择条目查看详情。</p>"
            "<p style='color:gray'>顶部搜索框支持按 英文 tag / 中文翻译 / 说明 / 别名 过滤。</p>"
        )

    # ------------------------------------------------------------- 动作
    def copy_current_tag(self):
        node = self._current_node if self._current_node is not None else self.selected_node()
        if not node or node.get("type") in ("link", "group_label", "group", "dataset"):
            return
        tags = node.get("tags") or ([node["tag"]] if node.get("tag") else [])
        if not tags:
            return
        text = ", ".join(tags)
        QApplication.clipboard().setText(text)
        self.status_label.setText(f"已复制: {text}")

    def open_wiki_page(self):
        node = self._current_node if self._current_node is not None else self.selected_node()
        if not node:
            return
        if node.get("type") == "link":
            url = node.get("url", "")
        else:
            tags = node.get("tags") or ([node["tag"]] if node.get("tag") else [])
            if not tags:
                return
            from urllib.parse import quote
            url = "https://danbooru.donmai.us/wiki_pages/" + quote(str(tags[0]).replace(" ", "_"))
        if not url:
            return
        QDesktopServices.openUrl(QUrl(url))
