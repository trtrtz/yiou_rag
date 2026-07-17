# YIOU Agentic RAG Ingestion

本目录用于实现报告类文档的解析与切分，为后续 Embedding、混合检索、Reranker 与引用返回提供结构化输入。

当前重点覆盖以下能力：

- 解析 HTML、PDF、MinerU 解析结果 ZIP
- 识别目录结构并生成 `toc_node`
- 生成带页码与定位信息的 `block`
- 在目录边界内切分 `chunk`

## 项目结构

```text
yiou_agentic_rag/
  README.md
  requirements.txt
  demo.py
  fetch_real_samples.py
  inspect_real_samples.py
  sample_document.json
  parsed/
  rag_ingestion/
    __init__.py
    chunker.py
    mineru_connect.py
    mineru_parser.py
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

## 核心数据结构

当前对外输出统一为三层：

- `toc_node`
  目录标题锚点，包含层级、页码范围、标题路径
- `block`
  正文基础单元，包含文本、页码、字符区间、`toc_node_id`
- `chunk`
  检索切分结果，包含 `atomic_chunks`、`parent_chunks`、`summary_chunks`

主要字段定义见 [rag_ingestion/models.py](/Users/tingzhou/Desktop/yiou/yiou_agentic_rag/rag_ingestion/models.py)。

## 运行示例

```bash
cd /Users/tingzhou/Desktop/yiou/yiou_agentic_rag
source .venv/bin/activate
python3 demo.py
```

示例脚本会输出：

- 文档基础信息
- `block` 数量
- `atomic_chunks`、`parent_chunks`、`summary_chunks` 数量
- 若干 `atomic_chunk` 预览

## PDF 解析

### 1. 本地 PDF

```bash
cd /Users/tingzhou/Desktop/yiou/yiou_agentic_rag
source .venv/bin/activate

python3 rag_ingestion/pdf_parser.py \
  --input sample.pdf \
  --backend native \
  --output parsed/sample.parsed.json \
  --pretty
```

常用参数：

- `--backend native`
  使用本地 PDF 解析链路
- `--backend ocr`
  强制 OCR
- `--force-ocr`
  在 `native` 模式下强制使用 OCR
- `--output`
  指定输出 JSON 路径
- `--stdout`
  同时打印 JSON 到终端

### 2. MinerU 解析结果 ZIP

当 MinerU 已返回 ZIP 结果时，可直接解析：

```bash
cd /Users/tingzhou/Desktop/yiou/yiou_agentic_rag
source .venv/bin/activate

python3 rag_ingestion/pdf_parser.py \
  --input parsed/mineru_task/<task_id>/<task_id>.zip \
  --backend mineru-zip \
  --report-id sample_zip \
  --title sample_zip \
  --output parsed/sample_zip.parsed.json \
  --pretty
```

### 3. 通过 MinerU URL 模式提交任务

当文件可通过公网直链访问时，可直接提交 URL，无需先手动下载到本地：

```bash
cd /Users/tingzhou/Desktop/yiou/yiou_agentic_rag
source .venv/bin/activate
export MINERU_API_TOKEN="<token>"

python3 rag_ingestion/mineru_connect.py \
  --source-url "https://example.com/report.pdf" \
  --model-version vlm \
  --output-dir parsed/mineru_task \
  --report-id sample_remote \
  --title sample_remote
```

该脚本会完成以下步骤：

1. 调用 MinerU 创建任务
2. 轮询任务状态
3. 下载返回的 ZIP
4. 自动解析 ZIP 并生成 `.parsed.json`

## 输出结构

解析结果默认保存为 `*.parsed.json`，顶层包含三部分：

- `document`
  文档主体，包含 `toc_nodes`、`blocks` 与元数据
- `chunks`
  切分结果，包含 `atomic_chunks`、`parent_chunks`、`summary_chunks`
- `stats`
  数量统计

典型结构示意：

```json
{
  "document": {
    "report_id": "sample4",
    "title": "sample4",
    "toc_nodes": [],
    "blocks": []
  },
  "chunks": {
    "atomic_chunks": [],
    "parent_chunks": [],
    "summary_chunks": []
  },
  "stats": {
    "block_count": 0,
    "toc_node_count": 0,
    "atomic_chunk_count": 0,
    "parent_chunk_count": 0,
    "summary_chunk_count": 0
  }
}
```

## 检查 TOC 与 Chunk

### 查看 `toc_node`

```bash
cd /Users/tingzhou/Desktop/yiou/yiou_agentic_rag

python3 - <<'PY'
import json
from pathlib import Path

path = Path("parsed/sample4.parsed.json")
data = json.loads(path.read_text(encoding="utf-8"))

for node in data["document"]["toc_nodes"]:
    print(
        f'{node["node_id"]}\t'
        f'level={node["level"]}\t'
        f'pages={node["start_page"]}-{node["end_page"]}\t'
        f'title={node["title"]}\t'
        f'path={" > ".join(node["path"])}'
    )
PY
```

### 查看 `atomic_chunk`

```bash
cd /Users/tingzhou/Desktop/yiou/yiou_agentic_rag

python3 - <<'PY'
import json
from pathlib import Path

path = Path("parsed/sample4.parsed.json")
data = json.loads(path.read_text(encoding="utf-8"))

for chunk in data["chunks"]["atomic_chunks"][:10]:
    print("=" * 80)
    print(chunk["chunk_id"], chunk["page_no_start"], chunk["page_no_end"], chunk["toc_node_id"])
    print(chunk["text"][:300])
PY
```

## 真实样本检查

如需在可访问相关接口的环境中检查真实样本：

```bash
cd /Users/tingzhou/Desktop/yiou/yiou_agentic_rag
source .venv/bin/activate
python3 fetch_real_samples.py --limit 5
python3 inspect_real_samples.py --input real_samples.json
```

带筛选条件的示例：

```bash
python3 fetch_real_samples.py \
  --page 1 \
  --page-size 20 \
  --limit 5 \
  --param-str '[{"key":"title","character":"and","operator":"@","value":"智能声学","child":[]}]'
```

## 当前解析与切分规则

### 目录识别

目录来源按以下优先级处理：

1. PDF 原生 outline
2. 目录页识别
3. 正文标题反推
4. MinerU layout / markdown 辅助回填

### Block 归属

每个 `block` 会尽量归属到一个 `toc_node_id`，并保留：

- `page_no_start`
- `page_no_end`
- `char_start`
- `char_end`
- `bboxes`

### Chunk 策略

`chunker.py` 当前采用“目录边界 + 语义单元”的切分方式：

- 不跨主 `toc_node`
- 尽量不跨子 `toc_node`
- 尽量避免知识断裂、表格截断与逻辑中断
- PPT 或 slide-like 文档优先按页切分
- 报告型 PDF 在目录节点内继续按段落、列表、表格、章节引导段聚合

详细规则见：

- [chunking_rules_summary.md](/Users/tingzhou/Desktop/yiou/chunking_rules_summary.md)
- [report_toc_driven_rag_plan.md](/Users/tingzhou/Desktop/yiou/report_toc_driven_rag_plan.md)
- [toc_rag_end_to_end_notes.md](/Users/tingzhou/Desktop/yiou/toc_rag_end_to_end_notes.md)

## 当前状态

当前版本已完成：

- `toc_node + block + chunk` 统一输出模型
- PDF / MinerU ZIP / MinerU URL 模式解析链路
- TOC 去重与按页范围归属
- 报告型文档 TOC 驱动切分
- slide-like 文档一页一 chunk 优化

当前版本尚未完成：

- Embedding 生成与存储
- 关键词与向量混合检索
- Reranker 重排
- 句级或 bbox 级引用返回
- FastAPI 服务封装
- Docker 部署与离线评测集

## 后续规划

1. 生成并存储 `atomic_chunk`、`summary_chunk` 的 Embedding
2. 建立关键词与向量混合召回
3. 引入 Reranker 做二阶段重排
4. 返回带 `toc_node` 与页码的可核验引用
5. 建立 30 至 50 条测试问题并开展离线评测
6. 封装为 FastAPI 服务
7. 完成 Docker 部署
