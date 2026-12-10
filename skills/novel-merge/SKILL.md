---
name: novel-merge
description: 把 D:\\workspace\\dsh-default\\story_parts 目录下 frag_*.md 的小说碎片，用大语言模型的阅读与重写能力读入上下文，整合成一套连贯的小说，写入 novella.md。仅使用 read 和 write 工具，不用 python 或 powershell。
---

# 小说碎片合并（novel-merge）

用你作为语言模型的能力，把分散的故事碎片合并成一套连贯、可读的小说。全程只使用 read 和 write 两个文件工具，不要用 python、powershell 或任何脚本命令。

## 步骤

1. 读取大纲（了解故事脉络）：用 read 读 `D:/workspace/dsh-default/story_parts/outline.md`。若不存在就跳过。
2. 读取全部碎片：先 read `D:/workspace/dsh-default/story_parts/frag_001.md`，再 `frag_002.md`，再 `frag_003.md`…… 依次往下，直到某个编号的文件不存在为止。每个碎片用一次 read 读入（碎片会进入你的上下文）。这些 read 就是为了把碎片放进上下文，供你阅读与整理。
3. 在上下文里整理、合并（这是语言模型的核心工作）：
   - 按情节顺序把碎片排好。碎片编号大体即情节/时间顺序，一般照编号来；若某两段明显颠倒或有重复，按内容调整。
   - 在碎片之间补少量自然的过渡句，让它们读起来连贯流畅。
   - 合并重复、矛盾的地方；保留各碎片的具体细节、心理与氛围描写，尽量保留原文用词，不推翻创意。
   - 成品是一套完整的小说正文，可保留原有的节/段结构，分章时加“# 第N章 标题”更佳。
4. 输出：用 write 把合并后的完整小说写入 `D:/workspace/dsh-default/story_parts/novella.md`。
5. 如果碎片非常多、无法一次性放进上下文，就分两段：先 read 前半批碎片并 write 出前半段到 novella.md；再 read 后半批碎片；随后 read 回刚写的 novella.md，用 write 把「已写前半段 + 后半批整理」整体写回 novella.md。确保最后 novella.md 是完整的一套。
6. 若用户要求合并后存到其它文件名或路径，写到用户指定的位置即可。

## 约束

- 只用 read 和 write 工具；不使用任何脚本、python、powershell、shell 命令。
- 改变文本的唯一手段是你的语言能力（阅读 + 重写），不是程序。
- 不要改动 frag_*.md 或 outline.md 源文件；结果只写到 novella.md（或用户指定路径）。
- 不要自我评价、不要解释过程；直接写出合并后的成果。
