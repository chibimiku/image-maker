# 投稿年龄分级判定规则（age_limit）

本规则适用于 Publish Server 的单图 / 多图投稿 JSON。`age_limit` 只看**最终成图实际可见内容**，不看生成档位、提示词意图、参考图、标签、角色设定或作者自述。

## 生成时自动判定

`age_limit` 是 tag / 描述 / provenance 同一次 JSON 生成里的派生字段，不做单独的后处理步骤：

- 视觉分析 / 写 sidecar 的模型在同一次 JSON 输出里给出受控证据列表 `age_limit_evidence`。
- 落盘前由 `utils/age_limit.py` 的 `derive_age_limit()` / `ensure_age_limit()` 根据证据自动写入 `age_limit`；模型即使把 4 档/吊袜带/短裙写成 `r-15`，也会被证据自动纠正为 `all`。
- Publish sidecar 的 `ensure_age_limit(payload)` 读取 `provenance.age_limit_evidence` 并自动推导顶层 `age_limit`，无需额外生成。
- `tools/check_publish_age_limit.py` 只是审计/兜底检查，不是另一步生成流程；可在入队前顺手运行，但不应成为人工补字段的替代。

## 判定表

| age_limit | 实际成图必须满足 |
|---|---|
| `all` | 衣装完整遮盖；没有可见内衣（文胸、内裤、安全裤等）；没有露出乳房/乳头/乳晕、裸露臀部或性器官；没有明确性行为或血腥暴力。 |
| `r-15` | 非露骨上限：可见内衣（文胸、内裤等）、露出乳房/乳头/乳晕、裸露臀部，或轻度非血腥暴力；没有直接露出性器官，也没有明确性行为。 |
| `r-18` | 直接露出性器官，或画面存在明确性行为。 |
| `r-18g` | 猎奇/血腥，或性内容伴随血腥暴力。 |

## 不会升档的内容

以下内容即使出现在 4 档或 5 档，只要没有上表中的升级证据，仍判 `all`：

- 吊袜带、过膝袜、叠穿短袜、短裙、高开衩、裙摆下露出大腿
- 露肩、锁骨、乳沟/事业线、低领口、透视薄纱但不露乳头或内衣
- 外衣滑落、披肩半解、束腰松开，但胸部和私密部位仍被不透明衣物遮住
- 暗示性姿势、脸红、微张口、半睁眼、娇羞或暧昧神态
- 泳装、运动背心、紧身衣外穿，但没有可见内衣或裸露

**不要把“可见胸部”理解为“可见乳沟”。** 只有实际露出乳房、乳晕或乳头，才是 `r-15` 依据。**不要把“4 档”当成 `r-15` 的同义词。** 4 档是画面暧昧程度，不是平台年龄标签。

## 写元数据前必须做的检查

1. 打开该张最终成图（不是参考图、不是过程图、不是缩略图），逐项检查：可见内衣？露出乳房/乳头/乳晕？裸露臀部？性器官？明确性行为？轻度暴力？
2. 在 `provenance.age_limit_evidence` 写入受控证据项列表：
   - `all` 可用：`full_coverage`、`garter_and_thighhighs`、`off_shoulder_or_cleavage`、`suggestive_only`、`swimsuit_or_leotard`
   - `r-15` 必须至少包含一项：`visible_underwear`、`bare_breasts`、`bare_buttocks`、`mild_violence`
   - `r-18` 必须至少包含一项：`genitalia`、`explicit_sex`
   - `r-18g` 必须至少包含一项：`gore`、`sexual_violence`
3. 在 `provenance.age_limit_review` 用一句话写明实际观察到的覆盖/裸露情况。
4. 生成脚本落盘前调用 `ensure_age_limit()`；审计时可运行校验脚本，有错误不得入队：

```powershell
python tools/check_publish_age_limit.py "data/<日期>/<批次>/outputs"
```

脚本会检查 `age_limit` 与 `provenance.age_limit_evidence` 是否自洽。缺少证据、用 `garter_and_thighhighs` / `suggestive_only` 等 `all` 证据却标 `r-15`、或标 `r-15` 却写入 `genitalia` / `explicit_sex` 都会报错。

## 示例

- 短裙 + 吊袜带 + 过膝袜 + 脸红半睁眼，无露内衣/裸体 → `all`，证据 `["full_coverage","garter_and_thighhighs","suggestive_only"]`
- 外衣敞开，直接看到文胸或内裤 → `r-15`，证据包含 `visible_underwear`
- 上衣滑落，实际露出乳头或乳房 → `r-15`，证据包含 `bare_breasts`
- 完全没有衣物遮挡，直接露出性器官 → `r-18`，证据包含 `genitalia`
- 明确性行为画面 → `r-18`，证据包含 `explicit_sex`
