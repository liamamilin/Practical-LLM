# 动手做大模型（Practical LLM）

**从零训练到微调实战** · *米霖*

一本面向工程师的动手实践 Quarto 书籍：从零实现 BPE 分词器与 mini-GPT，亲手跑通预训练、SFT 指令微调、LoRA/QLoRA、DPO 偏好对齐、数据工程、评估、多模态 VLM 到量化推理部署。

## 全书结构

- **第一部分：原理与从零实现**（第 1–4 章）：大模型全景、Tokenizer & BPE、手写 mini-GPT、预训练
- **第二部分：微调实战**（第 5–8 章）：指令微调 SFT、LoRA & PEFT、QLoRA 显存优化、偏好对齐 DPO
- **第三部分：评估与落地**（第 9–12 章）：数据工程、模型评估、多模态 VLM、部署与推理优化
- **参考文献**：`references.qmd` + `references.bib`

## 仓库目录

```text
.
├── _quarto.yml                 # Quarto 书籍配置（含 resources 与交互加载器）
├── index.qmd                   # 书籍前言首页
├── chapter-01..12-*.qmd        # 12 章实战正文（每章配套 2 个浏览器交互实验）
├── code/                       # 每章可复现的 Python / PyTorch 实战脚本
├── assets/
│   ├── cover.svg               # 矢量封面
│   ├── favicon.svg             # 站点图标
│   ├── custom.css              # 暗/亮色自适应排版样式
│   ├── diagrams/               # 6 张原创 SVG 原理架构图
│   ├── toys.css                # 交互实验统一样式表
│   ├── toys-loader.html        # 有序脚本加载器
│   └── toys/                   # 零外部依赖 LLMToys 交互引擎（core + part1–3，共 24 个实验）
├── scripts/
│   └── verify_book.py          # 全书配置、SVG、文献与 24 个交互实验 1:1 校验脚本
├── docs/                       # 写作原则、进度记录与云 GPU 运行手册
└── .github/workflows/
    └── publish.yml             # 自动校验、Quarto 渲染与 GitHub Pages 双阶段部署
```

## 本地校验与预览

```bash
python3 scripts/verify_book.py
quarto preview
```
