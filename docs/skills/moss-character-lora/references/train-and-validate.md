# 训练与远程 ComfyUI 验收

## 确认目标环境

准备数据时可先保持 trainer 无关。训练前记录远端 ComfyUI 版本、工作流、实际使用的 MOSS-Image Base 或 SFT checkpoint 名与版本、加载格式、GPU 和可用显存。训练机可与推理服务器不同。以在目标工作流上可加载和产生预期效果的适配器为验收条件。开始训练前，选定确实支持该变体且能导出目标格式的训练器，优先按目标变体训练。切换 Base/SFT、转换或量化权重时单独验证兼容性。按 OpenMOSS 指南训练 Base 时冻结文本编码器。[OpenMOSS 中文指南](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE_ZH.md)

KohakuMossTrainer 是可用候选。其上游文档支持 Base/SFT、数据计划检查和 ComfyUI 格式导出。以安装版本对应的文档为准。按其 Quick start 依次检查环境，按 checkpoint、数据与 GPU 生成配置，检查数据计划、缓存、训练和导出。配置生成后核对使用的实际权重和导出类型，尤其核对 ComfyUI 的 attention 投影键布局。加载时检查匹配键与运行日志并做样图测试。[KohakuMossTrainer](https://github.com/KohakuBlueleaf/KohakuMossTrainer#quick-start)

## Caption 与导出校验

- 使用一个独特、固定拼写的角色触发短语。两套服装用同一个触发词，并为战服与日常服分别写明确服装描述。对姿势、镜头、背景、光照、表情和可选道具描述可见内容，避免把这些变量写进角色触发词。侧别无把握时回看角色卡和原图，caption 仅描述当前可见部分。
- 核心身份特征靠全组一致的像素和共用触发词学习。记录是否在 caption 中明示花饰、发型等特征，所有样本采用同一策略。验收同时测仅靠触发词和加明确特征描述的两种情况，记录哪一种可复现。若花饰只随战服出现，在可见的战服样本中显式标注，日常服不编写不可见配件。
- 默认用 `export/train/<id>.<ext>` 和同 stem 的 UTF-8 `<id>.txt` 中间格式。按训练器要求导出文件夹或 JSONL，检查训练器读到了正确的样本数、caption、分辨率桶和重复权重。检查裁切后关键配件仍可见，关闭左右翻转。验证参照和设定拼图放在训练根目录之外。
- 输出前确认每张图可解码、路径与哈希一致、caption 非空且包含正确触发词和服装、无孤立图片或 caption、无跨 split 重复。保留可复现的清单、配置、版本、训练随机种子和样图生成参数。检查日志与回放文件，分享时去掉密钥及会话凭证。

Caption 样例中 `mglara17` 仅是示例触发词，衣装按实际角色改写。

```text
mglara17, full-body three-quarter view, a blue magical-girl uniform with a pleated cape, stepping over a puddle, overcast city street
mglara17, waist-up profile, wearing a cream cardigan over a green blouse, reading by a window, soft morning light
```

## 短跑和盲测

1. 先用已审查的小训练集跑一个短试验。确认样本加载、训练、保存和目标格式导出能走通，再扩大训练。保存多个阶段的 checkpoint。记录 rank、学习率、优化器、步数、分辨率与有效批量。数值从当前训练器针对目标权重与显存的配置开始，一次只比较少数变量。
2. 固定 seed、提示、尺寸、采样器和底模，对比无 LoRA 与数个 checkpoint 的 LoRA 结果。在同一 checkpoint 比较多个 LoRA 强度。两套服装分别用新动作、新场景和不同景别测试，加入两侧、背面、脸部特写和至少一个故事镜头。再做一组保持 seed、镜头和场景一致、只替换服装描述的配对测试。选择用户认得的身份、左右饰件稳定、按提示换装且姿势背景有响应的 checkpoint。
3. 如果日常服总混进战服，检查服装标注与样本分布。若脸稳定但背景和构图反复复现，减少重复样本，补独立姿势或比较更早 checkpoint。若花饰仍常错侧，补正确侧面与背面并去掉镜像。每轮记录改动与前后对照，达到项目预算时停在最好可复现的版本。
4. 交付 ComfyUI 适配器、适用 checkpoint 和加载节点信息、推荐强度范围、两套服装提示词、对照图和失败场景。只有完成目标运行时的加载与样图检查才标记「远程已验收」。远端登录、文件传输或 GPU 运行依据用户提供的目标与授权执行。
