/* ==========================================================================
   Part 3 Interactive Labs (Chapters 09–12) — 数据、评估、多模态与部署
   ========================================================================== */
(function (L) {
  'use strict';

  // Ch 09 Lab 1: Instruction Data Cleaning & Quality-vs-Quantity Simulator
  L.register(
    'ch09-data-quality-filter',
    {
      badge: 'Ch 09 · 清洗管线模拟',
      title: '五阶段数据清洗漏斗与质量-数量权衡模拟器',
      subtitle: '勾选不同清洗关卡，观察原始脏数据如何被精炼为高信噪比微调集。',
    },
    (root, { h, meter }) => {
      const stages = [
        { label: '1. 格式校验（去除空字段/乱码）', drop: 0.14, gain: 16 },
        { label: '2. 长度过滤（去过短敷衍/超长截断）', drop: 0.12, gain: 14 },
        { label: '3. 精确 + 近似去重（MinHash / SimHash）', drop: 0.22, gain: 22 },
        { label: '4. 低质/模板化回答清洗（去 AI 味套话）', drop: 0.18, gain: 24 },
        { label: '5. 人工/强模型抽检复核', drop: 0.08, gain: 18 },
      ];
      const on = [true, true, true, false, false];
      const keepM = meter({ label: '保留样本数（初始 10,000 条）', value: 6000, max: 10000, tone: 'accent', suffix: ' 条' });
      const qualM = meter({ label: '微调有效信噪比（模型增益预测）', value: 62, tone: 'success' });
      const list = h('div', { class: 'llm-grid-2' });
      const out = h('div', { class: 'llm-callout' });

      function update() {
        let count = 10000;
        let q = 18;
        stages.forEach((s, i) => {
          if (on[i]) { count = Math.round(count * (1 - s.drop)); q += s.gain; }
        });
        q = Math.min(99, q);
        keepM.update(count, 'accent', `${count} 条`);
        qualM.update(q, q >= 80 ? 'success' : q >= 55 ? 'warn' : 'danger');
        out.className = `llm-callout tone-${q >= 80 ? 'success' : 'warn'}`;
        out.innerHTML = q >= 80
          ? `<strong>LIMA 原则生效：</strong>虽然样本从 10,000 条精简至 ${count} 条，但高信噪比数据微调效果显著优于万条脏数据。`
          : `<strong>信噪比偏低：</strong>当前保留 ${count} 条，但残留重复与低质模板会直接拉低 SFT 回答质量，建议开启去重与低质过滤。`;
      }

      stages.forEach((s, i) => {
        const cb = h('input', { type: 'checkbox', checked: on[i], onChange: (e) => { on[i] = e.target.checked; update(); } });
        list.appendChild(h('label', { style: { display: 'flex', gap: '0.5rem', alignItems: 'center', padding: '0.45rem 0.6rem', border: '1px solid var(--toy-border)', borderRadius: '8px', cursor: 'pointer' } }, cb, h('span', {}, s.label)));
      });

      update();
      root.append(list, h('div', { class: 'llm-grid-2' }, keepM, qualM), out);
    }
  );

  // Ch 09 Lab 2: Domain vs General Data Mix Tuner
  L.register(
    'ch09-data-mix-tuner',
    {
      badge: 'Ch 09 · 数据配比调优',
      title: '领域微调数据与通用数据配比调优器',
      subtitle: '调节垂直领域数据占比，平衡专业表现与通用对话能力不退化。',
    },
    (root, { h, slider, meter }) => {
      const state = { domainPct: 75 };
      const domM = meter({ label: '目标领域专业表现', value: 84, tone: 'success' });
      const genM = meter({ label: '通用对话与安全拒答能力', value: 78, tone: 'accent' });
      const out = h('div', { class: 'llm-callout' });

      function update() {
        const d = state.domainPct;
        const dom = Math.min(96, Math.round(35 + d * 0.62));
        const gen = Math.max(25, Math.round(98 - Math.max(0, d - 50) * 1.15));
        domM.update(dom, dom >= 75 ? 'success' : 'warn');
        genM.update(gen, gen >= 70 ? 'success' : gen >= 50 ? 'warn' : 'danger');
        out.className = `llm-callout tone-${d >= 60 && d <= 85 ? 'success' : 'warn'}`;
        out.innerHTML = d > 90
          ? '<strong>纯领域过拟合风险：</strong>混入 15%–30% 通用高质量指令数据（Replay），能有效防止模型在非领域问题上答非所问。'
          : d < 40
          ? '<strong>领域信号偏弱：</strong>通用数据占比过高，目标领域的格式与术语习得速度较慢。'
          : '<strong>推荐混合区间（领域 60%–85% + 通用 15%–40%）：</strong>兼顾专业深度与通用鲁棒性。';
      }

      const s1 = slider({ label: '目标领域数据占比（其余为通用回放数据）', min: 10, max: 100, unit: '%', value: state.domainPct, onChange: (v) => { state.domainPct = v; update(); } });
      update();
      root.append(s1, h('div', { class: 'llm-grid-2' }, domM, genM), out);
    }
  );

  // Ch 10 Lab 1: Eval Metrics & LLM-as-a-Judge Bias Simulator
  L.register(
    'ch10-eval-metrics-lab',
    {
      badge: 'Ch 10 · 评估体系对比',
      title: '三层评估方法（规则 / 基准 / LLM-as-a-Judge）对比器',
      subtitle: '切换任务类型，查看最可靠的评估指标及常见裁判偏差防护措施。',
    },
    (root, { h }) => {
      const tasks = [
        { name: 'JSON / SQL / 代码生成', best: '自动可执行规则校验（Schema / 单元测试 Pass@1）', trap: '不要用 BLEU/ROUGE 评代码，格式等价但字符串不同会被误判。', tip: '100% 确定性优先，成本最低。' },
        { name: '知识问答 / 数学推理', best: '客观抽取精确匹配（Exact Match）+ 过程抽检', trap: '公开榜单易受训练数据污染（Contamination），高分不等于真泛化。', tip: '维护私有留出集（Hold-out Set）。' },
        { name: '开放写作 / 客服风格', best: 'LLM-as-a-Judge（配 Rubric 评分细则 + 位置交换消偏）', trap: '裁判模型普遍存在“偏好更长回答（Verbosity Bias）”与“偏爱首位（Position Bias）”。', tip: '成对比较时交换 A/B 顺序跑两次取一致结果。' },
      ];
      let idx = 0;
      const pills = h('div', { class: 'llm-row' });
      const box = h('div', { class: 'llm-panel' });

      function render() {
        pills.innerHTML = '';
        tasks.forEach((t, i) => {
          pills.appendChild(h('button', { type: 'button', class: `llm-btn llm-btn-sm ${i === idx ? 'is-active' : ''}`, onClick: () => { idx = i; render(); } }, t.name));
        });
        const t = tasks[idx];
        box.innerHTML = '';
        box.append(
          h('h5', { style: { color: 'var(--toy-success)' } }, `推荐评估方案：${t.best}`),
          h('div', { style: { margin: '0.35rem 0', color: 'var(--toy-danger)' } }, `典型陷阱：${t.trap}`),
          h('div', { class: 'llm-callout' }, `工程纪律：${t.tip}`)
        );
      }

      render();
      root.append(pills, box);
    }
  );

  // Ch 10 Lab 2: Benchmark Contamination & Real-World Gap Simulator
  L.register(
    'ch10-contamination-checker',
    {
      badge: 'Ch 10 · 评测可信度模拟',
      title: '数据污染与线上真实表现落差模拟器',
      subtitle: '调节评测集泄露比例与样本量，观察榜单分数如何虚高掩盖真实能力。',
    },
    (root, { h, slider, meter }) => {
      const state = { trueAcc: 68, leakPct: 25, sampleN: 100 };
      const pubM = meter({ label: '公开榜单表面得分', value: 76, tone: 'warn' });
      const realM = meter({ label: '线上未见样本真实得分', value: 68, tone: 'accent' });
      const out = h('div', { class: 'llm-callout' });

      function update() {
        const pub = Math.min(99, Math.round(state.trueAcc * (1 - state.leakPct / 100) + 96 * (state.leakPct / 100)));
        const ci = (1.96 * Math.sqrt((state.trueAcc / 100) * (1 - state.trueAcc / 100) / state.sampleN) * 100).toFixed(1);
        pubM.update(pub, pub - state.trueAcc >= 8 ? 'danger' : 'warn');
        realM.update(state.trueAcc, 'accent');
        out.className = `llm-callout tone-${pub - state.trueAcc >= 8 ? 'danger' : 'success'}`;
        out.innerHTML = `<strong>虚高水分：+${pub - state.trueAcc}%</strong> · 在 N=${state.sampleN} 样本下，95% 置信区间误差为 <strong>±${ci}%</strong>（若两模型分差小于 ±${ci}%，差异可能只是随机噪声）。`;
      }

      const s1 = slider({ label: '模型真实泛化准确率', min: 30, max: 95, unit: '%', value: state.trueAcc, onChange: (v) => { state.trueAcc = v; update(); } });
      const s2 = slider({ label: '评测集训练污染比例', min: 0, max: 60, unit: '%', value: state.leakPct, onChange: (v) => { state.leakPct = v; update(); } });
      const s3 = slider({ label: '评测集样本数 N', min: 20, max: 500, step: 20, value: state.sampleN, onChange: (v) => { state.sampleN = v; update(); } });

      update();
      root.append(h('div', { class: 'llm-grid-3' }, s1, s2, s3), h('div', { class: 'llm-grid-2' }, pubM, realM), out);
    }
  );

  // Ch 11 Lab 1: ViT Patch Token Count & Context Budget Calculator
  L.register(
    'ch11-vlm-patch-calc',
    {
      badge: 'Ch 11 · 视觉 Token 计算器',
      title: '图像分辨率 → ViT Patch Token 数与上下文开销计算器',
      subtitle: '调节图像尺寸、Patch 大小与多图数量，算清一张图在 VLM 里到底等价于多少个文本 Token。',
    },
    (root, { h, slider, meter }) => {
      const state = { res: 448, patch: 14, images: 2, merge2x2: 1 };
      const tokM = meter({ label: '视觉 Token 占用（相对 4096 上下文）', value: 20, max: 4096, tone: 'accent', suffix: ' tok' });
      const out = h('div', { class: 'llm-callout' });

      function update() {
        const grid = Math.floor(state.res / state.patch);
        const rawPerImg = grid * grid;
        const perImg = state.merge2x2 ? Math.ceil(rawPerImg / 4) : rawPerImg;
        const total = perImg * state.images;
        tokM.update(Math.min(4096, total), total > 2048 ? 'danger' : total > 1024 ? 'warn' : 'success', `${total} tokens`);
        out.innerHTML = `单图切分为 <strong>${grid}×${grid} = ${rawPerImg}</strong> 个 Patch${state.merge2x2 ? `（经 2×2 Pixel Shuffle 压缩后为 <strong>${perImg}</strong> tokens/图）` : ''} · ${state.images} 张图共消耗 <strong>${total}</strong> 视觉 Token。`;
      }

      const s1 = slider({ label: '图像边长分辨率（px）', min: 224, max: 1008, step: 112, unit: 'px', value: state.res, onChange: (v) => { state.res = v; update(); } });
      const s2 = slider({ label: 'Patch 边长（常见 14 / 16）', min: 14, max: 28, step: 2, unit: 'px', value: state.patch, onChange: (v) => { state.patch = v; update(); } });
      const s3 = slider({ label: '输入图片张数', min: 1, max: 8, value: state.images, unit: ' 张', onChange: (v) => { state.images = v; update(); } });
      const toggle = h('button', {
        type: 'button',
        class: 'llm-btn llm-btn-sm is-active',
        onClick: (e) => {
          state.merge2x2 = state.merge2x2 ? 0 : 1;
          e.target.className = `llm-btn llm-btn-sm ${state.merge2x2 ? 'is-active' : ''}`;
          e.target.textContent = state.merge2x2 ? '✓ 已开启 2×2 视觉 Token 压缩（4× 降长）' : '未开启 Token 压缩（原始 Patch 全送入）';
          update();
        },
      }, '✓ 已开启 2×2 视觉 Token 压缩（4× 降长）');

      update();
      root.append(h('div', { class: 'llm-grid-3' }, s1, s2, s3), h('div', { class: 'llm-row' }, toggle), tokM, out);
    }
  );

  // Ch 11 Lab 2: VLM 2-Stage Training Stepper
  L.register(
    'ch11-vlm-alignment-stepper',
    {
      badge: 'Ch 11 · 训练阶段调试',
      title: 'VLM 两阶段训练（对齐 → 视觉指令微调）单步演练',
      subtitle: '分步查看每个阶段哪些模块冻结、哪些模块解冻，理解为何不能一上来全量猛训。',
    },
    (root, { h }) => {
      const stages = [
        { name: '阶段 1：特征对齐（Pretrain Alignment）', vit: '❄️ 冻结', proj: '🔥 全量训练', llm: '❄️ 冻结', desc: '用海量图文对（Caption）把视觉特征映射到 LLM 语义空间，不破坏已有的语言与视觉能力。' },
        { name: '阶段 2：视觉指令微调（Visual SFT）', vit: '❄️ 冻结或低 LR 解冻', proj: '🔥 继续训练', llm: '🔥 LoRA / 全量微调', desc: '用多模态问答、OCR、图表理解指令集微调，让模型学会看图按指令作答。' },
      ];
      let step = 0;
      const dots = h('div', { class: 'llm-step-dots' });
      const grid = h('div', { class: 'llm-grid-3' });
      const note = h('div', { class: 'llm-callout tone-success' });

      function render() {
        dots.innerHTML = '';
        stages.forEach((s, i) => {
          dots.appendChild(h('button', { type: 'button', class: `llm-step-dot ${i === step ? 'is-current' : 'is-done'}`, onClick: () => { step = i; render(); } }, s.name));
        });
        const s = stages[step];
        grid.innerHTML = '';
        grid.append(
          h('div', { class: 'llm-panel' }, h('h5', {}, 'Vision Encoder (ViT)'), h('div', { style: { fontWeight: 700 } }, s.vit)),
          h('div', { class: 'llm-panel' }, h('h5', {}, 'Projector (MLP)'), h('div', { style: { fontWeight: 700 } }, s.proj)),
          h('div', { class: 'llm-panel' }, h('h5', {}, 'LLM Decoder'), h('div', { style: { fontWeight: 700 } }, s.llm))
        );
        note.textContent = s.desc;
      }

      render();
      root.append(dots, grid, note);
    }
  );

  // Ch 12 Lab 1: KV Cache Memory & Concurrency Simulator
  L.register(
    'ch12-kv-cache-sim',
    {
      badge: 'Ch 12 · 推理显存模拟',
      title: 'KV Cache 显存占用与并发上限模拟器（7B 模型）',
      subtitle: '调节上下文长度、并发 Batch Size 与 GQA 分组比例，观察为何长上下文高并发时 KV Cache 会吃光显存。',
    },
    (root, { h, slider, meter }) => {
      const state = { seqLen: 4096, batch: 8, gqaDiv: 4 }; // 7B: 32 layers, 32 heads, head_dim=128, FP16=2 bytes
      const kvM = meter({ label: 'KV Cache 显存占用（相对 24GB 显存）', value: 4, max: 24, tone: 'accent', suffix: ' GB' });
      const totalM = meter({ label: '总推理显存（INT4 权重 4.2GB + KV Cache）', value: 8.2, max: 24, tone: 'success', suffix: ' GB' });
      const out = h('div', { class: 'llm-callout' });

      function update() {
        const kvBytes = 2 * 32 * (32 / state.gqaDiv) * 128 * state.seqLen * state.batch * 2;
        const kvGb = kvBytes / (1024 ** 3);
        const totGb = 4.2 + kvGb;
        kvM.update(Math.min(24, kvGb), kvGb > 14 ? 'danger' : kvGb > 8 ? 'warn' : 'accent', `${kvGb.toFixed(2)} GB`);
        totalM.update(Math.min(24, totGb), totGb > 22 ? 'danger' : totGb > 16 ? 'warn' : 'success', `${totGb.toFixed(2)} GB`);
        out.className = `llm-callout tone-${totGb > 22 ? 'danger' : 'success'}`;
        out.innerHTML = totGb > 22
          ? `<strong>24GB 显卡 OOM 风险：</strong>${state.batch} 路并发 × ${state.seqLen} 上下文的 KV Cache 达 <strong>${kvGb.toFixed(2)} GB</strong>。建议开启 GQA、KV Cache FP8 量化或使用 vLLM PagedAttention。`
          : `<strong>运行安全：</strong>借助 ${state.gqaDiv}:1 GQA，KV Cache 仅占 <strong>${kvGb.toFixed(2)} GB</strong>，可在 24GB 显卡稳定支撑 ${state.batch} 路并发。`;
      }

      const s1 = slider({ label: '单请求上下文长度（Tokens）', min: 1024, max: 32768, step: 1024, value: state.seqLen, onChange: (v) => { state.seqLen = v; update(); } });
      const s2 = slider({ label: '并发请求数（Batch Size）', min: 1, max: 32, value: state.batch, onChange: (v) => { state.batch = v; update(); } });
      const s3 = slider({ label: 'GQA 压缩比（1=MHA, 4=GQA4, 8=GQA8）', min: 1, max: 8, step: 1, value: state.gqaDiv, onChange: (v) => { state.gqaDiv = v; update(); } });

      update();
      root.append(h('div', { class: 'llm-grid-3' }, s1, s2, s3), h('div', { class: 'llm-grid-2' }, kvM, totalM), out);
    }
  );

  // Ch 12 Lab 2: Deployment Engine Strategy Matrix
  L.register(
    'ch12-deploy-engine-matrix',
    {
      badge: 'Ch 12 · 推理引擎选型',
      title: 'vLLM vs. llama.cpp / Ollama vs. SGLang 选型决策器',
      subtitle: '根据你的硬件环境与并发场景，快速匹配最合适的开源推理部署栈。',
    },
    (root, { h }) => {
      const engines = [
        { name: 'llama.cpp / Ollama', hw: 'Mac Apple Silicon / CPU / 消费级单卡', quant: 'GGUF (Q4_K_M / Q8_0)', best: '个人本机离线运行、单用户开发调试、极简一键启动', weak: '高并发多用户吞吐弱于 GPU 连续批处理引擎。' },
        { name: 'vLLM', hw: 'Linux + NVIDIA GPU (A10 / 4090 / A100 / H100)', quant: 'AWQ / GPTQ / FP8', best: '生产环境高并发 API 服务，PagedAttention + Continuous Batching 吞吐拉满', weak: '不支持纯 CPU/Mac 轻量本机体验。' },
        { name: 'SGLang', hw: 'Linux + NVIDIA GPU 集群', quant: 'FP8 / INT4 / RadixAttention', best: '多轮对话、Agent 长系统提示词复用（RadixAttention 前缀缓存）与结构化 JSON 输出', weak: '生态组件迭代快，运维门槛略高于 Ollama。' },
      ];
      let idx = 0;
      const pills = h('div', { class: 'llm-row' });
      const grid = h('div', { class: 'llm-grid-2' });

      function render() {
        pills.innerHTML = '';
        engines.forEach((e, i) => {
          pills.appendChild(h('button', { type: 'button', class: `llm-btn llm-btn-sm ${i === idx ? 'is-active' : ''}`, onClick: () => { idx = i; render(); } }, e.name));
        });
        const e = engines[idx];
        grid.innerHTML = '';
        grid.append(
          h('div', { class: 'llm-panel' }, h('h5', {}, '硬件与量化格式'), h('div', {}, `硬件：${e.hw}`), h('div', { style: { marginTop: '0.25rem' } }, `格式：${e.quant}`)),
          h('div', { class: 'llm-panel' }, h('h5', { style: { color: 'var(--toy-success)' } }, '优势与取舍'), h('div', {}, `优势：${e.best}`), h('div', { style: { marginTop: '0.25rem', color: 'var(--toy-muted)' } }, `取舍：${e.weak}`))
        );
      }

      render();
      root.append(pills, grid);
    }
  );
})(window.LLMToys);
