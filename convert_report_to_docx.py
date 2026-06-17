#!/usr/bin/env python3
"""
将 设计报告.md 转换为 Word 文档（设计报告.docx）。

- 第七节「使用说明」替换为「参见 README.md」
- 依赖：python-docx（无需 pandoc）
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

ROOT = Path(__file__).resolve().parent
MD_PATH = ROOT / "设计报告.md"
DOCX_PATH = ROOT / "设计报告.docx"


def set_run_font(run, western: str = "Times New Roman", east_asia: str = "宋体", size: int = 12) -> None:
    """设置中西文字体（Word 需分别指定）。"""
    run.font.name = western
    run.font.size = Pt(size)
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east_asia)


def simplify_math(text: str) -> str:
    """将常见 LaTeX 符号转为 Word 可读文本。"""
    text = text.replace(r"\,", " ")
    text = text.replace(r"\text{kHz}", "kHz")
    text = text.replace(r"\Delta", "Δ")
    text = text.replace(r"\log_2", "log₂")
    text = text.replace(r"\approx", "≈")
    text = text.replace(r"\sum", "Σ")
    text = text.replace(r"\pi", "π")
    text = text.replace(r"\alpha", "α")
    text = text.replace(r"\cos", "cos")
    text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", text)
    text = re.sub(r"\\([a-zA-Z]+)", r"\1", text)
    text = text.replace("{", "").replace("}", "")
    return text.strip()


def apply_inline_format(paragraph, text: str, size: int = 12) -> None:
    r"""解析 **粗体**、`代码` 与 \(行内公式\)。"""
    pattern = re.compile(
        r"(\*\*.+?\*\*|`[^`]+`|\([^)]*\\[^)]*\)|[^*`\\]+|\*|\`|\\|\(|\))",
        re.DOTALL,
    )
    # 更可靠的分段解析
    parts: list[tuple[str, str]] = []
    i = 0
    while i < len(text):
        if text.startswith("**", i):
            end = text.find("**", i + 2)
            if end != -1:
                parts.append(("bold", text[i + 2 : end]))
                i = end + 2
                continue
        if text[i] == "`":
            end = text.find("`", i + 1)
            if end != -1:
                parts.append(("code", text[i + 1 : end]))
                i = end + 1
                continue
        if text.startswith(r"\(", i):
            end = text.find(r"\)", i + 2)
            if end != -1:
                parts.append(("math", text[i + 2 : end]))
                i = end + 2
                continue
        parts.append(("text", text[i]))
        i += 1

    for kind, chunk in parts:
        if not chunk:
            continue
        if kind == "bold":
            run = paragraph.add_run(chunk)
            run.bold = True
            set_run_font(run, size=size)
        elif kind == "code":
            run = paragraph.add_run(chunk)
            run.font.name = "Consolas"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
            run.font.size = Pt(size - 1)
            run.font.color.rgb = RGBColor(0x80, 0x00, 0x00)
        elif kind == "math":
            run = paragraph.add_run(simplify_math(chunk))
            run.italic = True
            set_run_font(run, size=size)
        else:
            run = paragraph.add_run(chunk)
            set_run_font(run, size=size)


def add_paragraph(doc: Document, text: str, style: str | None = None, size: int = 12) -> None:
    p = doc.add_paragraph(style=style)
    apply_inline_format(p, text, size=size)


def add_code_block(doc: Document, lines: list[str]) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Pt(18)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run("\n".join(lines))
    run.font.name = "Consolas"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
    run.font.size = Pt(10)


def parse_table_row(line: str) -> list[str]:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return cells


def is_table_sep(line: str) -> bool:
    return bool(re.match(r"^\|?[\s\-:|]+\|?$", line.strip()))


def add_table(doc: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    cols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=cols)
    table.style = "Table Grid"
    for r_idx, row in enumerate(rows):
        for c_idx in range(cols):
            cell = table.rows[r_idx].cells[c_idx]
            cell.text = ""
            p = cell.paragraphs[0]
            text = row[c_idx] if c_idx < len(row) else ""
            apply_inline_format(p, simplify_math(text), size=10)


def preprocess_md(content: str) -> str:
    """替换第七节为 README 引用。"""
    pattern = re.compile(
        r"## 七、使用说明[\s\S]*?(?=---\s*\n\s*\*课程设计|\Z)",
        re.MULTILINE,
    )
    replacement = (
        "## 七、环境与使用\n\n"
        "程序安装、依赖配置、运行命令及 GUI 操作说明，请参见项目根目录 **README.md**。\n\n"
    )
    content = pattern.sub(replacement, content)
    return content


def md_to_docx(md_text: str, out_path: Path) -> None:
    doc = Document()
    # 默认正文样式
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(12)

    lines = md_text.splitlines()
    i = 0
    in_code = False
    code_lines: list[str] = []
    table_rows: list[list[str]] = []

    while i < len(lines):
        line = lines[i]

        # 代码块
        if line.strip().startswith("```"):
            if in_code:
                add_code_block(doc, code_lines)
                code_lines = []
                in_code = False
            else:
                in_code = True
            i += 1
            continue
        if in_code:
            code_lines.append(line)
            i += 1
            continue

        # 表格
        if line.strip().startswith("|"):
            if is_table_sep(line):
                i += 1
                continue
            table_rows.append(parse_table_row(line))
            i += 1
            # 预读后续表格行
            while i < len(lines) and lines[i].strip().startswith("|"):
                if is_table_sep(lines[i]):
                    i += 1
                    continue
                table_rows.append(parse_table_row(lines[i]))
                i += 1
            add_table(doc, table_rows)
            table_rows = []
            continue

        stripped = line.strip()

        if stripped == "---":
            i += 1
            continue

        if not stripped:
            i += 1
            continue

        # 标题
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            title = stripped[level:].strip()
            if level == 1:
                p = doc.add_heading(level=0)
                apply_inline_format(p, title, size=18)
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            elif level == 2:
                p = doc.add_heading(level=1)
                apply_inline_format(p, title, size=16)
            elif level == 3:
                p = doc.add_heading(level=2)
                apply_inline_format(p, title, size=14)
            else:
                p = doc.add_heading(level=3)
                apply_inline_format(p, title, size=12)
            i += 1
            continue

        # 块级公式
        if stripped.startswith(r"\["):
            math_lines = [stripped.lstrip(r"\[")]
            i += 1
            while i < len(lines) and not lines[i].strip().endswith(r"\]"):
                math_lines.append(lines[i])
                i += 1
            if i < len(lines):
                math_lines.append(lines[i].strip().rstrip(r"\]"))
                i += 1
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(simplify_math(" ".join(math_lines)))
            run.italic = True
            set_run_font(run)
            continue

        # 有序列表
        m_num = re.match(r"^(\d+)\.\s+(.*)", stripped)
        if m_num:
            p = doc.add_paragraph(style="List Number")
            apply_inline_format(p, m_num.group(2))
            i += 1
            continue

        # 无序列表
        if stripped.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            apply_inline_format(p, stripped[2:])
            i += 1
            continue

        # 斜体脚注行
        if stripped.startswith("*") and stripped.endswith("*") and not stripped.startswith("**"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(stripped.strip("*"))
            run.italic = True
            set_run_font(run, size=11)
            i += 1
            continue

        # 普通段落（ASCII 流程图用等宽）
        if any(ch in stripped for ch in "┌┐└┘│─▶▼"):
            add_code_block(doc, [line.rstrip() for line in [stripped]])
            i += 1
            continue

        add_paragraph(doc, stripped)
        i += 1

    doc.save(out_path)


def main() -> None:
    if not MD_PATH.is_file():
        raise FileNotFoundError(f"未找到: {MD_PATH}")
    content = MD_PATH.read_text(encoding="utf-8")
    content = preprocess_md(content)
    md_to_docx(content, DOCX_PATH)
    print(f"已生成: {DOCX_PATH}")


if __name__ == "__main__":
    main()
