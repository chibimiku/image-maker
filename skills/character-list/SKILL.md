---
name: character-list
description: 快捷角色清单。用户说「角色清单 / 有哪些角色 / 列出角色 / 角色列表 / char list / list characters」时，直接运行 tools/char_list.py 输出 data/char（submodule submodules/image-maker-characters 的本地链接）的角色一览；不做分析、不读完整人设、不出图。
---

# 快捷角色清单

## 触发

用户要求查看角色清单、角色列表、有哪些角色、角色一览，或英文 `char list` / `list characters`。

## 执行

1. 从仓库根目录运行：

   ```powershell
   python tools/char_list.py
   ```

   如果用户明确给出筛选条件（例如“大一”“眼镜”“临湖大学”“girls-daily”），追加 `--tag 关键词`、`--school 关键词` 或 `--category 分类`。
2. 直接把命令输出的 Markdown 表格发给用户；不要先读 `README.md`、`characters.json` 的详细字段、图片或任何生图工具。
3. 除非用户明确要求，否则不要推荐角色、不要分析人设、不要出图、不要修改文件。
4. `character_index.json` 缺失时脚本会自动回退到 `characters.json`；链接缺失时脚本会直接读取 `submodules/image-maker-characters`。仅当脚本不可用时，才手动读取 `data/char/character_index.json` 输出同样的表。
