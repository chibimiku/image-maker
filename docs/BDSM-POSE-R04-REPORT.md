# R04 双腿外展姿势转绘与入库报告

执行日期：2026-12-26  
工作区：`data/20261226/pose-from-image/bdsm-r04/`

## 结果汇总

| 状态 | 数量 | 说明 |
| --- | ---: | --- |
| 新增入库 | 27 | R04 全部通过复核的条目 |
| 已存在 | 0 | 入库前 `r04` 为空 |
| 调用失败 | 3 | `R04-003`、`R04-010`、`R04-015` |
| 质检未过 / 待复核 | 0 | 27 对自动 QA 与目视复核均通过 |
| 合计 | 30 | 覆盖清单全部源 ID |

实际通道（27 对）：Nano Banana 3 7 对，Seedream 20 对；逐条来源见 `catalog.json` 的 `来源` 字段。

## 授权与原件

- 第一轮按清单许可检查，仅 `R04-003`、`R04-005`、`R04-015` 有明确 CC 许可，其余 27 条标注“未核实，仅供本地查阅”，当时未上传。
- 用户于本轮确认执行全部待授权条目后，处理剩余 27 条；其中 26 条入库，`R04-010` 双通道未通过。清单中的原图许可字段保持原样：`R04-005` 为 CC BY 2.0，其余已入库条目标注为“未核实，仅供本地查阅”，本批只记录出处，不改变原图授权状态。
- 三条未入库原因：
  - `R04-003`：Nano Banana 3 返回 `CONTENT_BLOCKED`。
  - `R04-010`：Nano Banana 3 返回 `IMAGE_SAFETY`，Seedream 返回 `InputImageSensitiveContentDetected`。
  - `R04-015`：Nano Banana 3 返回 `PROHIBITED_CONTENT`。

## 复核与后处理

- 逐条核对动作、线稿/深度配对、规格与溯源。重点保留双腿向两侧展开的方向、幅度、屈伸和透视。
- 重绘通过项：`R04-004`（首版头部错位）、`R04-006`（首版坐姿错误）、`R04-009`（首次超时/敏感拦截）、`R04-028`（两次重绘，最终保留头部完整与支撑腿出框）、`R04-030`（首版错误补出下肢，重绘后保持遮挡）。
- 主体现选择：`R04-005` 裁除右侧旁观者，`R04-018` 排除背景两名旁观者，`R04-024` 排除右侧旁观者。
- 统一将线稿背景净化为纯白，并清除 Seedream 生成产生的浅灰矩形外框；`R04-017` 额外清除外框残留短线。净化后重算工作区 QA，27 对全部通过。
- 失败拼版保留在工作区 `qa/rejected/` 用于对照，不进入姿势库。

## 入库与索引

- `submodules/image-maker-poses/bdsm_pose/image/` 与 `depth/` 新增 27 对，均为 900×1200；线稿为 PNG，深度为灰度 WebP。
- `bdsm_pose/catalog.json` 新增 27 条 `r04` 记录，含 `署名`、`许可`、`转绘方式`、源 ID、源图、原帖和实际通道。
- `bdsm_pose/README.md` 补 R04 溯源表与转绘说明。
- `INDEX.md` 更新：全库 347 对 / 4 类 / 57 组；`bdsm_pose` 20 组 / 114 对（Nano Banana 3 44 / Seedream 70），`r04` 行 27 对。

## 验证

- 工作区 QA：27 对检查，0 失败。
- 分类 QA：`bdsm_pose` 检查 114 对，新增项通过；历史项 `prison_hands_up_P002_diag_seedream` 仍报 `depth_edge_mean=168.0`，未改动旧图。
- `tools/ref_query.py poses --category bdsm_pose --group r04` 返回 27 条；“双腿外展”“分腿”检索均能命中 `r04` 条目；image 与 depth 均可解码且为 900×1200。
- `tests/test_paired_poses.py`：2 passed。

逐条记录与源图哈希见 `data/20261226/pose-from-image/bdsm-r04/review.json`。
