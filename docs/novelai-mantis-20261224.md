# 紫晶法杖对战螳螂 · NovelAI V4.5 Full

本页记录最初单图实验。后续已完成双图接入与 V2 至 V5 的出图对照，见[八张图的比较和参数](novelai-mantis-comparison.md)与[长期提示词指南](novelai-prompt-guide.md)。

## 实际生成

2026-12-24 只提交了一次生图。余额由 10,000 降到 9,995 Anlas。图片和角色锚点保留在本机。

- [成图](../data/20261224/novelai/221516-90d074d3.png) · 1216×832
- [战服三视图](../submodules/image-maker-characters/girls-guro/mslavcrest12/anchors/battle-turnaround-v1.png) · 1536×1024 · 唯一附件，用于银白发、紫晶瞳、淡紫花瓣裙、白蕾丝手套和原画风。头像仅本地核对。
- PNG 的 Comment 确认参考模式为 `character&style`，强度 0.85，还原度 0.5。Euler Ancestral、Karras、28 步、Guidance 5、Rescale 0、种子 82461722。没有单独的角色提示词。
- [完整正向词](../prompts/novelai-mslavcrest12-mantis.txt) 与图片的 prompt 一致。下面命令的负向词与图片 uc 一致。此处加入了离线预览开关。

```powershell
python -X utf8 tools/novelai_gen.py --prompt-file prompts/novelai-mslavcrest12-mantis.txt --image "submodules/image-maker-characters/girls-guro/mslavcrest12/anchors/battle-turnaround-v1.png" --reference-mode "character&style" --reference-strength 0.85 --reference-fidelity 0.5 --size 1216x832 --steps 28 --scale 5 --seed 82461722 --negative-prompt "lowres, worst quality, bad anatomy, bad hands, extra fingers, fused hands, multiple views, character sheet, turnaround, multiple girls, duplicate, chibi, simple background, looking at viewer, insect girl, humanoid insect, text, watermark, logo, gore, nudity" --dry-run
```

## 画质检查

[官方画质标签](https://docs.novelai.net/en/image/qualitytags/)按模型区分。V4.5 Full 网页开关会在末尾加入 `location, very aesthetic, masterpiece, no text`。原请求用 `qualityToggle=false`、`ucPreset=3`，手写了其中三个词，放在场景叙述之前。不能仅凭缺一个 location 断定画质差。画面已有完整森林背景，更明显的问题是人物面部占幅小、胸前星徽被背身挡住、受力姿态偏直、杖尾多出弯刃。

[官方负向预设](https://docs.novelai.net/en/image/undesiredcontent/)有 Light、Heavy、Human Focus 和 Furry Focus。原图使用自定义负向，偏重手部、人数和转面图，没有约束杖形、背身和瞳孔。新版采用自选通用缺陷词，人物和螳螂分别加限制。参考 [官方分角色写法](https://docs.novelai.net/en/image/multiplecharacters/)。

[官方采样建议](https://docs.novelai.net/en/image/stepsguidance/)与 [Reddit 的 V4.5 Full 经验](https://www.reddit.com/r/NovelAi/comments/1kzwti6/)都支持先保留 Guidance 5。[社区精准参考讨论](https://www.reddit.com/r/NovelAi/comments/1rcoauy/)还提到高强度容易把底图特征一同带入。单张结果无法区分画风参考和模型自己的贡献。

## 改进版 · 仅做离线校验

[正向词](../prompts/novelai-mslavcrest12-mantis-v2.txt) 和 [负向词](../prompts/novelai-mslavcrest12-mantis-v2-negative.txt) 分别包含场景、魔法师和螳螂三段。把镰状前肢只写给螳螂，人物持一根直杖。让双方面部靠近受力点，使用斜构图、前膝屈曲、逆光轮廓及同色反光。保留原始采样参数，建议先用角色模式。若只比较提示词，请保持原来的 `"character&style"` 模式。

```powershell
python -X utf8 tools/novelai_gen.py --prompt-file prompts/novelai-mslavcrest12-mantis-v2.txt --image "submodules/image-maker-characters/girls-guro/mslavcrest12/anchors/battle-turnaround-v1.png" --reference-mode "character" --reference-strength 0.85 --reference-fidelity 0.5 --size 1216x832 --steps 28 --scale 5 --seed 82461722 --negative-prompt-file prompts/novelai-mslavcrest12-mantis-v2-negative.txt --dry-run
```

## 画风参考选择

- [Precise Reference](https://docs.novelai.net/en/image/precisereference/) 可单用画风，也能同时参考角色和画风。只想沿用人物时选角色。画风模式适合使用一张已经体现目标线条、明暗、材质的完整插画。本项目此次只实测了联合模式。
- [Vibe Transfer](https://docs.novelai.net/en/image/vibetransfer/) 能借用色调、质感及构图，也可能带入不想要的背景。当前和精准参考不能并用，本次没有调用该功能。
