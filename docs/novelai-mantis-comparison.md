# 魔法师与螳螂 · 八张同种子对照

2026-12-24 至 25　·　NovelAI Diffusion V4.5 Full　·　1216×832　·　种子 82461722

**战斗构图选 H，面部画风选 E。** H 的双手、杖身和杖头更完整。E 的眼睛、发丝与柔光更接近 Puracotte 样图。两张都没有准确复现前肢与法杖交叉的接触点。

[返回写法指南](novelai-prompt-guide.md)　·　[最初的单段提示词与成图](novelai-mantis-20261224.md)　·　[查看全部请求参数](novelai-mantis-requests.json)

## 控制条件

- 角色取自 [mslavcrest12 战服三视图](../submodules/image-maker-characters/girls-guro/mslavcrest12/anchors/battle-turnaround-v1.png)。银白发、紫晶眼、淡紫战服、星徽、手套和蝴蝶结由此图定义。全部实验的角色强度 0.85，还原度 0.50。
- [Puracotte 主画风图](../data/style-ref/puracotte-single-146924823-p0.jpg) 只用于画风。画风参数依次为界面中的强度和还原度。A 由战服图兼任，B、G 无独立画风图，C、D 为 0.70 / 0.50，E、F、H 为 1.00 / 0.85。
- 固定 Euler Ancestral、Karras、28 步、Guidance 5。每张 PNG 中的场景、两段角色词及负向词、参考图用途和权重均已与预检核对。图片路径相对仓库，需保留本机 data 目录。
- 三组独立比较为 A → B 的首图用途、B → C 和 G → H 的画风图有无、D → E 的画风力度。C → D 和 E → F 只变正向词。F → G 同时改变正负词和参考配置，不能单独归因。

## A / B　同一张战服图要不要兼任画风

| A · 战服兼画风 | B · 只留角色 |
| --- | --- |
| [![A](../data/20261224/novelai/230832-0a1c3acd.png)](../data/20261224/novelai/230832-0a1c3acd.png) | [![B](../data/20261224/novelai/230911-d3688f27.png)](../data/20261224/novelai/230911-d3688f27.png) |

原图的杖尾像镰刀。A、B 使用 V2 分角色提示词和自定义负向词，已能看到较完整的星形杖头和服装近景。A 杖身靠近前臂，中央有悬空火花。B 胸前蝴蝶结和腰部绑带更清楚。两者杖头都指向左上方。

## C / D　文字如何改变施法方向

| C · 加入 Puracotte | D · 重写格挡动作 |
| --- | --- |
| [![C](../data/20261224/novelai/231012-c349b63e.png)](../data/20261224/novelai/231012-c349b63e.png) | [![D](../data/20261224/novelai/231140-2160d273.png)](../data/20261224/novelai/231140-2160d273.png) |

对照 B → C，增加独立画风后，眼睛和蝴蝶结更亮，右侧的螳螂抬起头，战斗仍像对峙。C → D 只换 V3 正向词，强调双手向右上方推杖后，法杖转向对手，前肢与杖头之间仍有空隙。

## E / F　法杖与光束谁更醒目

| E · 加强 Puracotte | F · 魔法束交战 |
| --- | --- |
| [![E](../data/20261224/novelai/231436-76a302fc.png)](../data/20261224/novelai/231436-76a302fc.png) | [![F](../data/20261224/novelai/231526-058d7ed9.png)](../data/20261224/novelai/231526-058d7ed9.png) |

D → E 只改画风强度和还原度。E 的紫瞳反光、轻薄发梢和粉紫色亮面最接近样图，但耳下发束和手指不够稳定。F 用 V4 正向词改为连续施法，读得出攻击方向，不过亮束吞没杖头，手部重叠，命中部位也没有落到指定前肢。

## G / H　最后一轮画风对照

| G · 第五版仅角色 | H · 第五版双参考 |
| --- | --- |
| [![G](../data/20261225/novelai/013243-02b8029c.png)](../data/20261225/novelai/013243-02b8029c.png) | [![H](../data/20261225/novelai/013310-5b404dd5.png)](../data/20261225/novelai/013310-5b404dd5.png) |

两图使用相同的 V5 正负词。G 中森林和战服的冷暖分离清楚，螳螂外骨骼细节更多，但握手位置靠得太近。H 中两手分开，银杆、金环、紫晶均能辨认，眼神和杖头方向一致。实际杖头抵近螳螂颈侧，未准确命中前肢。

## 复现命令

V2 至 V5 指提示词版本。V2、V3、V4 共用[第二版负向词](../prompts/novelai-mslavcrest12-mantis-v2-negative.txt)，V5 使用[第五版负向词](../prompts/novelai-mslavcrest12-mantis-v5-negative.txt)。下列命令逐张预览，均不会联网。

### A · 战服兼画风

```powershell
python -X utf8 tools/novelai_gen.py --prompt-file prompts/novelai-mslavcrest12-mantis-v2.txt --image "submodules/image-maker-characters/girls-guro/mslavcrest12/anchors/battle-turnaround-v1.png" --reference-mode "character&style" --reference-strength 0.85 --reference-fidelity 0.5 --size 1216x832 --steps 28 --scale 5 --seed 82461722 --negative-prompt-file prompts/novelai-mslavcrest12-mantis-v2-negative.txt --dry-run
```

### B · 只留角色

```powershell
python -X utf8 tools/novelai_gen.py --prompt-file prompts/novelai-mslavcrest12-mantis-v2.txt --image "submodules/image-maker-characters/girls-guro/mslavcrest12/anchors/battle-turnaround-v1.png" --reference-mode "character" --reference-strength 0.85 --reference-fidelity 0.5 --size 1216x832 --steps 28 --scale 5 --seed 82461722 --negative-prompt-file prompts/novelai-mslavcrest12-mantis-v2-negative.txt --dry-run
```

### C · 加入 Puracotte

```powershell
python -X utf8 tools/novelai_gen.py --prompt-file prompts/novelai-mslavcrest12-mantis-v2.txt --image "submodules/image-maker-characters/girls-guro/mslavcrest12/anchors/battle-turnaround-v1.png" --reference-mode "character" --reference-strength 0.85 --reference-fidelity 0.5 --size 1216x832 --steps 28 --scale 5 --seed 82461722 --negative-prompt-file prompts/novelai-mslavcrest12-mantis-v2-negative.txt --style puracotte-style-v2 --style-strength 0.7 --style-fidelity 0.5 --dry-run
```

### D · 重写格挡动作

```powershell
python -X utf8 tools/novelai_gen.py --prompt-file prompts/novelai-mslavcrest12-mantis-v3.txt --image "submodules/image-maker-characters/girls-guro/mslavcrest12/anchors/battle-turnaround-v1.png" --reference-mode "character" --reference-strength 0.85 --reference-fidelity 0.5 --size 1216x832 --steps 28 --scale 5 --seed 82461722 --negative-prompt-file prompts/novelai-mslavcrest12-mantis-v2-negative.txt --style puracotte-style-v2 --style-strength 0.7 --style-fidelity 0.5 --dry-run
```

### E · 加强 Puracotte

```powershell
python -X utf8 tools/novelai_gen.py --prompt-file prompts/novelai-mslavcrest12-mantis-v3.txt --image "submodules/image-maker-characters/girls-guro/mslavcrest12/anchors/battle-turnaround-v1.png" --reference-mode "character" --reference-strength 0.85 --reference-fidelity 0.5 --size 1216x832 --steps 28 --scale 5 --seed 82461722 --negative-prompt-file prompts/novelai-mslavcrest12-mantis-v2-negative.txt --style puracotte-style-v2 --style-strength 1 --style-fidelity 0.85 --dry-run
```

### F · 魔法束交战

```powershell
python -X utf8 tools/novelai_gen.py --prompt-file prompts/novelai-mslavcrest12-mantis-v4.txt --image "submodules/image-maker-characters/girls-guro/mslavcrest12/anchors/battle-turnaround-v1.png" --reference-mode "character" --reference-strength 0.85 --reference-fidelity 0.5 --size 1216x832 --steps 28 --scale 5 --seed 82461722 --negative-prompt-file prompts/novelai-mslavcrest12-mantis-v2-negative.txt --style puracotte-style-v2 --style-strength 1 --style-fidelity 0.85 --dry-run
```

### G · 第五版仅角色

```powershell
python -X utf8 tools/novelai_gen.py --prompt-file prompts/novelai-mslavcrest12-mantis-v5.txt --image "submodules/image-maker-characters/girls-guro/mslavcrest12/anchors/battle-turnaround-v1.png" --reference-mode "character" --reference-strength 0.85 --reference-fidelity 0.5 --size 1216x832 --steps 28 --scale 5 --seed 82461722 --negative-prompt-file prompts/novelai-mslavcrest12-mantis-v5-negative.txt --dry-run
```

### H · 第五版双参考

```powershell
python -X utf8 tools/novelai_gen.py --prompt-file prompts/novelai-mslavcrest12-mantis-v5.txt --image "submodules/image-maker-characters/girls-guro/mslavcrest12/anchors/battle-turnaround-v1.png" --reference-mode "character" --reference-strength 0.85 --reference-fidelity 0.5 --size 1216x832 --steps 28 --scale 5 --seed 82461722 --negative-prompt-file prompts/novelai-mslavcrest12-mantis-v5-negative.txt --style puracotte-style-v2 --style-strength 1 --style-fidelity 0.85 --dry-run
```

## 额度记录

A 首次请求 HTTP 500，余额保持 9,995。补全各角色中心点后得到 A。A 至 F 使用十次参考图，按[官方规则](https://docs.novelai.net/en/image/precisereference/)附加费预计 50 Anlas。跨日查询时为 9,345，相比起始余额另有 600 的差额，订阅接口不提供交易明细，无法归因。G、H 前后分别查到 9,345 与 9,330，差额 15 与三张参考图的附加费吻合。全部八张的预期参考图附加费共 65 Anlas。
