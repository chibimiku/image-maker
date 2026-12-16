from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from mosaic_studio.core import (  # noqa: E402
    BACKUP_DIR_NAME,
    MosaicDocument,
    Region,
)
from mosaic_studio.detector import (  # noqa: E402
    GENITAL_ANUS_CLASSES,
    LABEL_ZH,
    LABELS,
    SCOPE_ALL,
    SCOPE_GENITAL,
    SCOPE_GENITAL_EXPOSED,
    Detection,
    NudeNetDetector,
    classes_for_scope,
    decode_detections,
    regions_from_detections,
)

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "nudenet" / "320n.onnx"


def _noise_image(width: int = 160, height: int = 120, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def _write_image(path: Path, array: np.ndarray) -> Path:
    Image.fromarray(array).save(path)
    return path


def _make_document(tmp_path: Path, array: np.ndarray | None = None):
    array = _noise_image() if array is None else array
    source = _write_image(tmp_path / "source.png", array)
    return MosaicDocument.load(source), source, array


@pytest.fixture(scope="session")
def qapp():
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


@pytest.fixture
def window(qapp):
    from mosaic_studio.ui import MosaicWindow

    win = MosaicWindow()
    win.show()
    qapp.processEvents()
    yield win
    if win.doc is not None and win.doc.is_dirty:
        win.doc.mark_saved()
    win._saved_strength = int(win.block_spin.value())
    win.close()
    qapp.processEvents()


# --------------------------------------------------------------------------- 核心


def test_manual_region_only_pixelates_inside_rectangle(tmp_path):
    doc, _, original = _make_document(tmp_path)
    assert doc.add_region(Region(20, 10, 100, 80, label="手动"))
    out = doc.render_rgb(16)

    changed = (out != original).any(axis=2)
    assert changed[10:80, 20:100].all()
    mask = np.zeros(original.shape[:2], dtype=bool)
    mask[10:80, 20:100] = True
    assert not changed[~mask].any()

    # 马赛克后，区域内部相邻像素重复率明显高于原图噪点
    inside_before = np.mean(original[10:80, 20:100] != original[10:80, 19:99])
    inside_after = np.mean(out[10:80, 20:100] != out[10:80, 19:99])
    assert inside_after < inside_before * 0.6


def test_strength_change_is_live_and_global(tmp_path):
    doc, _, _ = _make_document(tmp_path)
    doc.add_region(Region(5, 5, 150, 115))
    fine = doc.render_rgb(6)
    coarse = doc.render_rgb(32)
    assert not np.array_equal(fine, coarse)
    assert len(np.unique(coarse.reshape(-1, 3), axis=0)) < len(
        np.unique(fine.reshape(-1, 3), axis=0)
    )


def test_undo_redo_snapshots_dirty_flag_and_new_action_clears_redo(tmp_path):
    doc, _, _ = _make_document(tmp_path)
    assert not doc.is_dirty and not doc.can_undo and not doc.can_redo

    r1 = Region(10, 10, 40, 40)
    r2 = Region(50, 50, 90, 90)
    assert doc.add_region(r1)
    assert doc.add_region(r2)
    assert len(doc.regions) == 2
    assert doc.is_dirty

    doc.mark_saved()
    assert not doc.is_dirty

    assert doc.undo()
    assert len(doc.regions) == 1
    assert doc.is_dirty
    assert doc.undo()
    assert len(doc.regions) == 0
    assert doc.is_dirty  # 已保存快照是 2 个区域，回到 0 个区域仍算未保存
    assert not doc.undo()

    assert doc.redo()
    assert doc.redo()
    assert len(doc.regions) == 2
    assert not doc.can_redo
    assert not doc.is_dirty

    assert doc.clear_regions()
    assert len(doc.regions) == 0
    assert doc.is_dirty
    assert doc.undo()
    assert len(doc.regions) == 2

    # 新增操作会清空 redo 栈
    assert doc.undo()
    assert doc.can_redo
    assert doc.add_region(Region(100, 100, 120, 120))
    assert not doc.can_redo


def test_batch_add_is_one_undo_step_and_out_of_bounds_regions_are_clipped(tmp_path):
    doc, _, _ = _make_document(tmp_path)
    assert doc.add_regions(
        [
            Region(-20, -10, 20, 30),
            Region(150, 110, 999, 999),
        ]
    )
    assert doc.regions[0] == Region(0, 0, 20, 30)
    assert doc.regions[1] == Region(150, 110, 160, 120)

    assert doc.undo()
    assert len(doc.regions) == 0
    assert doc.redo()
    assert len(doc.regions) == 2

    # 完全越界的区域不会产生一次空提交
    assert not doc.add_region(Region(500, 500, 600, 600))


def test_save_creates_verified_backup_before_atomic_replace(tmp_path):
    doc, source, original = _make_document(tmp_path)
    doc.add_region(Region(30, 30, 100, 90))
    original_bytes = source.read_bytes()

    result = doc.save(source, 12)
    assert result.path == source
    assert result.bytes_written == source.stat().st_size
    assert not doc.is_dirty
    assert result.backup_path is not None
    assert result.backup_path.is_file()
    assert result.backup_path.parent.name == BACKUP_DIR_NAME
    assert result.backup_path.read_bytes() == original_bytes

    saved = np.array(Image.open(source).convert("RGB"))
    assert not np.array_equal(saved, original)
    assert np.array_equal(saved[:30], original[:30])
    assert not list(tmp_path.glob(".*.mosaic-tmp-*"))

    # 第二次保存：备份的是“上一次保存的文件”，且不覆盖第一份原始备份
    first_saved_bytes = source.read_bytes()
    doc.add_region(Region(110, 20, 150, 60))
    second = doc.save(source, 12)
    assert second.backup_path is not None
    assert second.backup_path != result.backup_path
    assert second.backup_path.read_bytes() == first_saved_bytes
    backups = list((tmp_path / BACKUP_DIR_NAME).glob("*.png"))
    assert len(backups) == 2


def test_failed_backup_leaves_target_untouched_and_cleans_temp_file(tmp_path):
    doc, source, _ = _make_document(tmp_path)
    doc.add_region(Region(20, 20, 80, 80))
    original_bytes = source.read_bytes()
    # 用一个同名文件占住备份目录，强制备份阶段失败
    (tmp_path / BACKUP_DIR_NAME).write_bytes(b"block the backup directory")

    with pytest.raises(OSError):
        doc.save(source, 12)

    assert source.read_bytes() == original_bytes
    assert doc.is_dirty
    assert not list(tmp_path.glob(".*.mosaic-tmp-*"))


def test_save_as_does_not_touch_source_and_updates_document_path(tmp_path):
    doc, source, _ = _make_document(tmp_path)
    source_bytes = source.read_bytes()
    doc.add_region(Region(30, 30, 100, 90))
    output = tmp_path / "exports" / "mosaic.png"

    result = doc.save(output, 12)
    assert result.backup_path is None
    assert source.read_bytes() == source_bytes
    assert doc.path == output.resolve()
    assert not doc.is_dirty
    assert np.array_equal(np.array(Image.open(output).convert("RGB")), doc.render_rgb(12))


def test_exif_orientation_is_applied_and_orientation_tag_is_stripped(tmp_path):
    array = np.zeros((20, 30, 3), dtype=np.uint8)
    array[:, :15] = (220, 40, 40)
    array[:, 15:] = (30, 80, 220)
    rotated = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # 顺时针旋转 90 度显示
    Image.fromarray(array).save(rotated, quality=100, exif=exif)

    doc = MosaicDocument.load(rotated)
    assert (doc.width, doc.height) == (20, 30)
    upright = tmp_path / "upright.png"
    doc.save(upright)
    with Image.open(upright) as saved:
        assert saved.size == (20, 30)
        assert saved.getexif().get(0x0112) is None


def test_alpha_channel_is_preserved_when_saving_png(tmp_path):
    array = np.zeros((40, 60, 4), dtype=np.uint8)
    array[..., 0] = 120
    array[..., 1] = 200
    array[..., 2] = 30
    array[..., 3] = np.tile(np.linspace(0, 255, 60, dtype=np.uint8), (40, 1))
    source = _write_image(tmp_path / "alpha.png", array)

    doc = MosaicDocument.load(source)
    assert doc.has_alpha
    doc.add_region(Region(10, 10, 40, 30))
    output = tmp_path / "alpha_out.png"
    doc.save(output, 12)
    with Image.open(output) as saved:
        assert saved.mode == "RGBA"
        saved_array = np.array(saved)
        assert np.array_equal(saved_array[..., 3], array[..., 3])


# --------------------------------------------------------------------------- 检测


def test_decode_detections_maps_boxes_nms_and_handles_transposed_output():
    labels = list(LABELS)
    output = np.zeros((1, 22, 4), dtype=np.float32)
    # 1) 肛门，保留
    output[0, :4, 0] = (160.0, 160.0, 80.0, 80.0)
    output[0, 4 + labels.index("ANUS_EXPOSED"), 0] = 0.90
    # 2) 人脸，不同区域，保留（后续由范围过滤）
    output[0, :4, 1] = (30.0, 30.0, 20.0, 20.0)
    output[0, 4 + labels.index("FACE_FEMALE"), 1] = 0.80
    # 3) 与 1 高度重叠的生殖器框，被 NMS 抑制
    output[0, :4, 2] = (160.0, 160.0, 80.0, 80.0)
    output[0, 4 + labels.index("FEMALE_GENITALIA_EXPOSED"), 2] = 0.70
    # 4) 低于阈值，丢弃
    output[0, :4, 3] = (60.0, 60.0, 20.0, 20.0)
    output[0, 4 + labels.index("MALE_GENITALIA_EXPOSED"), 3] = 0.10

    for candidate in (output, output[0]):
        detections = decode_detections(
            candidate,
            image_width=160,
            image_height=120,
            scale=0.5,
            score_threshold=0.3,
        )
        by_label = {item.label: item for item in detections}
        assert set(by_label) == {"ANUS_EXPOSED", "FACE_FEMALE"}
        anus = by_label["ANUS_EXPOSED"]
        assert (anus.left, anus.top, anus.right, anus.bottom) == (60, 60, 100, 100)
        assert anus.score == pytest.approx(0.9, abs=1e-5)


def test_detection_boxes_are_clipped_to_image_bounds():
    labels = list(LABELS)
    output = np.zeros((1, 22, 1), dtype=np.float32)
    # model 坐标 (79,59)，scale=2 后框的右下角超出 160×120 图片边界
    output[0, :4, 0] = (79.0, 59.0, 20.0, 20.0)
    output[0, 4 + labels.index("ANUS_EXPOSED"), 0] = 0.9
    detections = decode_detections(
        output,
        image_width=160,
        image_height=120,
        scale=2.0,
        score_threshold=0.3,
    )
    assert len(detections) == 1
    item = detections[0]
    assert (item.left, item.top, item.right, item.bottom) == (138, 98, 160, 120)


def test_scope_class_filters_target_genital_classes_only():
    genital = classes_for_scope(SCOPE_GENITAL)
    exposed = classes_for_scope(SCOPE_GENITAL_EXPOSED)
    everything = classes_for_scope(SCOPE_ALL)
    assert {
        "FEMALE_GENITALIA_COVERED",
        "FEMALE_GENITALIA_EXPOSED",
        "MALE_GENITALIA_EXPOSED",
        "ANUS_EXPOSED",
        "ANUS_COVERED",
    } <= set(genital)
    assert "FACE_FEMALE" not in genital
    assert exposed < genital
    assert "FEMALE_BREAST_EXPOSED" in everything
    assert "FEMALE_BREAST_EXPOSED" not in genital


def test_regions_from_detections_adds_margin_min_size_and_skips_duplicates():
    detection = Detection("FEMALE_GENITALIA_EXPOSED", 0.91, 40, 40, 80, 80)
    regions, matched, skipped = regions_from_detections(
        [detection],
        image_width=160,
        image_height=120,
        classes=classes_for_scope(SCOPE_GENITAL),
        margin_ratio=0.10,
        min_size=16,
    )
    assert matched == 1 and skipped == 0
    assert len(regions) == 1
    region = regions[0]
    assert (region.left, region.top, region.right, region.bottom) == (36, 36, 84, 84)
    assert region.source == "auto"
    assert region.label == LABEL_ZH["FEMALE_GENITALIA_EXPOSED"]
    assert region.score == pytest.approx(0.91)

    # 人脸不在目标范围，不产生区域
    face = Detection("FACE_FEMALE", 0.99, 0, 0, 30, 30)
    regions, matched, skipped = regions_from_detections(
        [face],
        image_width=160,
        image_height=120,
        classes=classes_for_scope(SCOPE_GENITAL),
    )
    assert regions == [] and matched == 0 and skipped == 0

    # 与已有区域高度重叠时跳过
    existing = Region(36, 36, 84, 84)
    regions, matched, skipped = regions_from_detections(
        [detection],
        image_width=160,
        image_height=120,
        classes=classes_for_scope(SCOPE_GENITAL),
        margin_ratio=0.10,
        existing=[existing],
    )
    assert regions == [] and matched == 1 and skipped == 1

    # 小于最小尺寸的框会围绕中心扩大
    tiny = Detection("MALE_GENITALIA_EXPOSED", 0.8, 70, 50, 74, 54)
    regions, _, _ = regions_from_detections(
        [tiny],
        image_width=160,
        image_height=120,
        classes=classes_for_scope(SCOPE_GENITAL),
        margin_ratio=0.0,
        min_size=16,
    )
    assert len(regions) == 1
    assert regions[0].width >= 16 and regions[0].height >= 16


@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="NudeNet 模型文件不存在")
def test_local_nudenet_model_runs_and_returns_list():
    detector = NudeNetDetector(MODEL_PATH)
    ramp = np.tile(np.linspace(0, 255, 160, dtype=np.uint8), (120, 1))
    rgb = np.dstack([ramp, ramp[::-1], ramp])
    detections = detector.detect(rgb, score_threshold=0.5)
    assert isinstance(detections, list)
    assert not any(item.label in GENITAL_ANUS_CLASSES for item in detections)


# --------------------------------------------------------------------------- 界面


def _image_point_to_widget(canvas, x: float, y: float):
    from PyQt6.QtCore import QPoint

    return QPoint(
        int(round(canvas._offset.x() + x * canvas._zoom)),
        int(round(canvas._offset.y() + y * canvas._zoom)),
    )


def test_ui_draw_ctrl_z_redo_and_save_backup(window, qapp, tmp_path):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    image_path = _write_image(tmp_path / "photo.png", _noise_image(240, 180))
    assert window.open_path(image_path, skip_confirm=True)
    qapp.processEvents()
    assert window.act_save.isEnabled()
    assert not window.act_undo.isEnabled()
    assert window.auto_button.isEnabled()

    canvas = window.canvas
    start = _image_point_to_widget(canvas, 40, 30)
    end = _image_point_to_widget(canvas, 120, 100)
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
    QTest.mouseMove(canvas, end)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, end)
    qapp.processEvents()

    assert len(window.doc.regions) == 1
    region = window.doc.regions[0]
    assert abs(region.left - 40) <= 2
    assert abs(region.top - 30) <= 2
    assert abs(region.width - 80) <= 2
    assert abs(region.height - 70) <= 2
    assert window.region_list.count() == 1
    assert window.act_undo.isEnabled()
    assert window.windowTitle().find("*") >= 0

    # 焦点在数字输入框里时，Ctrl+Z 仍然撤销区域，而不是撤销 SpinBox 文字
    window.block_spin.setFocus()
    qapp.processEvents()
    QTest.keyClick(
        window.block_spin,
        Qt.Key.Key_Z,
        Qt.KeyboardModifier.ControlModifier,
    )
    qapp.processEvents()
    assert len(window.doc.regions) == 0
    assert window.region_list.count() == 0

    QTest.keyClick(
        window.block_spin,
        Qt.Key.Key_Y,
        Qt.KeyboardModifier.ControlModifier,
    )
    qapp.processEvents()
    assert len(window.doc.regions) == 1

    original_bytes = image_path.read_bytes()
    assert window.save() is True
    qapp.processEvents()
    backups = list((tmp_path / BACKUP_DIR_NAME).glob("*.png"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == original_bytes
    assert not window.doc.is_dirty
    assert "*" not in window.windowTitle()
    assert "mosaic_backups" in window.last_backup_label.text()

    # 只改块大小也会改变成图，应显示未保存标记；改回已保存值则标记消失
    window.block_spin.setValue(40)
    qapp.processEvents()
    assert "*" in window.windowTitle()
    window.block_spin.setValue(24)
    qapp.processEvents()
    assert "*" not in window.windowTitle()

    # 清空后可以整体撤销回来
    window.clear_regions()
    assert len(window.doc.regions) == 0
    window.undo()
    assert len(window.doc.regions) == 1


def test_ui_auto_detect_result_is_single_undo_step_and_ignores_faces(
    window, qapp, tmp_path
):
    image_path = _write_image(tmp_path / "auto.png", _noise_image(240, 180))
    assert window.open_path(image_path, skip_confirm=True)
    qapp.processEvents()

    token = object()
    window._detect_token = token
    detections = [
        Detection("FEMALE_GENITALIA_EXPOSED", 0.91, 60, 50, 100, 90),
        Detection("ANUS_EXPOSED", 0.80, 150, 100, 170, 120),
        Detection("FACE_FEMALE", 0.99, 0, 0, 30, 30),
    ]
    window._on_detect_succeeded(token, detections)
    qapp.processEvents()

    assert len(window.doc.regions) == 2
    assert all(region.source == "auto" for region in window.doc.regions)
    assert "女性生殖器" in window.doc.regions[0].label
    assert window.region_list.count() == 2
    assert "新增 2 个" in window.auto_status_label.text()
    assert window.act_undo.isEnabled()

    # 过期的识别结果（例如已切换到另一张图）必须被放弃
    window._on_detect_succeeded(object(), detections)
    assert len(window.doc.regions) == 2

    assert window.doc.undo()
    assert len(window.doc.regions) == 0
    assert window.doc.redo()
    assert len(window.doc.regions) == 2


def test_ui_auto_detect_again_skips_regions_already_covered(window, qapp, tmp_path):
    image_path = _write_image(tmp_path / "auto2.png", _noise_image(240, 180))
    assert window.open_path(image_path, skip_confirm=True)
    qapp.processEvents()

    detection = [Detection("FEMALE_GENITALIA_EXPOSED", 0.9, 60, 50, 100, 90)]
    token = object()
    window._detect_token = token
    window._on_detect_succeeded(token, detection)
    assert len(window.doc.regions) == 1

    window._on_detect_succeeded(token, detection)
    assert len(window.doc.regions) == 1
    assert "未新增区域" in window.auto_status_label.text()
