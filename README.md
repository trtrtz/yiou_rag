# YIOU Agentic RAG Ingestion

这个目录先实现 Agentic RAG 的前两部分能力：

- 解析 `yiou` 文档并保留页码、章节、段落等结构
- 设计并生成可用于后续检索的 Chunk

## 目录结构

```text
yiou_agentic_rag/
  README.md
  requirements.txt
  demo.py
  sample_document.json
  rag_ingestion/
    __init__.py
    chunker.py
    models.py
    parser.py
    pdf_parser.py
```

## 安装

```bash
cd /Users/tingzhou/Desktop/yiou/yiou_agentic_rag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 运行示例

```bash
python3 demo.py
```

运行后会输出：

- 解析后的 block 数量
- 自动识别的章节路径
- 生成的 `atomic_chunk`
- 聚合的 `parent_chunk`
- 一个文档级 `summary_chunk`

## 运行 PDF 解析

先安装依赖：

```bash
cd /Users/tingzhou/Desktop/yiou/yiou_agentic_rag
source .venv/bin/activate
pip install -r requirements.txt
```

然后可以直接运行：

```bash
python3 -m rag_ingestion.pdf_parser --input sample.pdf --pretty
```

也支持脚本方式：

```bash
python3 rag_ingestion/pdf_parser.py --input sample.pdf --pretty
```

默认会把结果保存成与 PDF 同目录的 `sample.parsed.json`。

输出 JSON 顶层会包含三部分：

- `document`：解析后的文档、章节、blocks
- `chunks`：生成的 `atomic_chunks`、`parent_chunks`、`summary_chunks`
- `stats`：block 和 chunk 数量统计

如果要指定输出文件：

```bash
python3 -m rag_ingestion.pdf_parser --input sample.pdf --output sample_output.json --pretty
```

如果还想同时把 JSON 打到终端：

```bash
python3 -m rag_ingestion.pdf_parser --input sample.pdf --pretty --stdout
```

## 拉取真实数据

如果你在可访问 `yiou` 内部接口的环境里，可以先拉几条真实样本：

```bash
cd /Users/tingzhou/Desktop/yiou/yiou_agentic_rag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 fetch_real_samples.py --limit 5
```

如果要带筛选条件：

```bash
python3 fetch_real_samples.py \
  --page 1 \
  --page-size 20 \
  --limit 5 \
  --param-str '[{"key":"title","character":"and","operator":"@","value":"智能声学","child":[]}]'
```

脚本会生成：

- [`real_samples.json`](/Users/tingzhou/Desktop/yiou/yiou_agentic_rag/real_samples.json) 如果你在当前目录执行

然后可以用下面的命令检查 parser 和 chunker 是否工作正常：

```bash
python3 inspect_real_samples.py --input real_samples.json
```

如果你希望和 `article-agent-demo` 里 `uvicorn` 服务走完全相同的真实取数逻辑，可以直接运行：

```bash
python3 uvicorn_style_fetch.py \
  --page 1 \
  --page-size 10 \
  --limit 5 \
  --fetch-detail \
  --output uvicorn_style_articles.json
```

这条脚本会严格复用现有工作流的取数思路：

- 先调真实 `yiou` 列表接口
- 再按 `reportId` 调真实详情接口
- 优先使用 `detail.content`
- 若正文为空，则回退到 `aiSummary -> summary -> title`

它会输出每篇真实文档的：

- block 数量
- atomic/parent chunk 数量
- 自动识别的章节路径
- 第一个 chunk 的预览文本

## 当前实现说明

### 1. 页码

`yiou` 当前正文主要来自 HTML，不带真实 PDF 页码，所以本实现使用“逻辑页码”：

- 默认每 `1500` 个字符映射为 1 页
- 每个 block 和 chunk 会记录 `page_no_start` 与 `page_no_end`
- 对 PDF 场景，已补充 `PdfDocumentParser` 接口，保留真实页码和页内 `bbox`

### 2. 章节识别

按以下优先级识别章节：

- HTML 标题标签：`h1/h2/h3/h4`
- 看起来像标题的独占行段落
- 中文编号标题规则
- 若没有明显标题，则落在默认章节 `正文`

### 3. Chunk 策略

- 基础粒度：`block`
- 原子 chunk：优先在同一章节内聚合到 `350-700` 字
- 最大 chunk 长度：`900`
- overlap：按 block 保留，目标重叠 `100` 字左右
- 父 chunk：每 2 到 4 个相邻 atomic chunk 聚合
- summary chunk：标题 + 摘要 + 前若干核心段落

## 后续可直接扩展

- 接 `yiou` 列表/详情接口做 ingestion
- 接 PDF layout backend，复用统一 `ParsedDocument -> Chunk` 流程
- 给 atomic/parent/summary chunk 生成 embedding
- 建关键词索引和向量索引
- 接 reranker 与 FastAPI

## PDF 解析补充

- 详细设计见 [`agentic_rag_pdf_parsing_note.md`](/Users/tingzhou/Desktop/yiou/agentic_rag_pdf_parsing_note.md)
- 代码接口见 [`pdf_parser.py`](/Users/tingzhou/Desktop/yiou/yiou_agentic_rag/rag_ingestion/pdf_parser.py)
