/* ==========================================================================
   Part 1 Interactive Labs (Chapters 01–04) — 原理与从零实现
   ========================================================================== */
(function (L) {
  'use strict';

  // Ch 01 Lab 1: Next-Token Softmax + Temperature / Top-p Sampling Simulator
  L.register(
    'ch01-next-token-sampler',
    {
      badge: 'Ch 01 · 采样参数模拟',
      title: 'Next-Token 概率分布与 Temperature / Top-p 采样模拟器',
      subtitle: '实时调节温度（Temperature）与核采样阈值（Top-p），观察模型“文本接龙”候选概率分布如何重塑。',
    },
    (root, { h, slider }) => {
      const baseLogits = [
        { tok: '"大"', z: 4.2 },
        { tok: '"大型"', z: 2.3 },
        { tok: '"所谓"', z: 1.9 },
        { tok: '"一种"', z: 1.5 },
        { tok: '"AI"', z: 1.0 },
        { tok: '"香蕉"', z: -1.8 },
      ];
      const state = { temp: 0.7, topP: 0.9 };
      const barsWrap = h('div', { style: { display: 'flex', flexDirection: 'column', gap: '0.45rem' } });
      const summary = h('div', { class: 'llm-callout' });

      function update() {
        const t = Math.max(0.1, state.temp);
        const scaled = baseLogits.map((b) => Math.exp(b.z / t));
        const sum = scaled.reduce((a, b) => a + b, 0);
        const probs = baseLogits.map((b, i) => ({ tok: b.tok, p: scaled[i] / sum })).sort((a, b) => b.p - a.p);

        let cum = 0;
        const kept = [];
        barsWrap.innerHTML = '';
        probs.forEach((item) => {
          const inNucleus = cum < state.topP || kept.length === 0;
          cum += item.p;
          if (inNucleus) kept.push(item.tok);
          const pct = (item.p * 100).toFixed(1);
          barsWrap.appendChild(
            h('div', { class: 'llm-meter', style: { opacity: inNucleus ? '1' : '0.38' } },
              h('div', { class: 'llm-meter-head' },
                h('span', {}, `${item.tok} ${inNucleus ? '✓ 候选池' : '× 被 Top-p 截断'}`),
                h('span', {}, `${pct}%`)
              ),
              h('div', { class: 'llm-meter-track' },
                h('div', { class: `llm-meter-fill ${inNucleus ? 'tone-accent' : 'tone-warn'}`, style: { width: `${Math.max(1, item.p * 100)}%` } })
              )
            )
          );
        });

        const mode = state.temp <= 0.3 ? '近贪心（确定性高，易重复）' : state.temp >= 1.3 ? '高发散（创意强，易幻觉）' : '均衡自然（常规对话推荐）';
        summary.className = `llm-callout tone-${state.temp >= 1.4 ? 'warn' : 'success'}`;
        summary.innerHTML = `<strong>当前采样状态：${mode}</strong> · 进入核采样候选池的 token：${kept.join('、')}`;
      }

      const s1 = slider({ label: 'Temperature（温度）', min: 0.1, max: 2.0, step: 0.1, value: state.temp, onChange: (v) => { state.temp = v; update(); } });
      const s2 = slider({ label: 'Top-p（核采样累计概率）', min: 0.2, max: 1.0, step: 0.05, value: state.topP, onChange: (v) => { state.topP = v; update(); } });

      update();
      root.append(h('div', { class: 'llm-grid-2' }, s1, s2), barsWrap, summary);
    }
  );

  // Ch 01 Lab 2: 4-Stage Pipeline Explorer
  L.register(
    'ch01-pipeline-comparator',
    {
      badge: 'Ch 01 · 全景对比器',
      title: '四阶段训练流水线资源与目标对比器',
      subtitle: '切换阶段查看数据规模、训练目标、核心产物与全书对应章节。',
    },
    (root, { h }) => {
      const stages = [
        { name: '1. 预训练 Pretraining', data: '万亿级无标注网页/代码/书籍', cost: '数千 GPU · 数周~数月', goal: 'Next-Token Prediction，压缩世界知识', out: 'Base 模型（会续写但不会听指令）', ch: '第 1–4 章' },
        { name: '2. 指令微调 SFT', data: '数千 ~ 十万级高质量问答对', cost: '单机/少量 GPU · 分钟~小时', goal: '学会对话模板与遵循指令格式', out: 'Instruct 模型（听得懂、按格式答）', ch: '第 5–7 章' },
        { name: '3. 偏好对齐 DPO', data: '数千 ~ 十万级偏好对 (Prompt, +, -)', cost: '单卡/少量 GPU · 小时级', goal: '拉大好回答与差回答的对数概率差', out: 'Aligned 模型（回答更好、更安全）', ch: '第 8 章' },
        { name: '4. 评估与量化部署', data: '评测基准 + 业务真实样本', cost: '单卡或 Mac 本地即可部署', goal: 'INT4/GGUF 降显存 + KV Cache 提吞吐', out: '生产级 OpenAI 兼容推理服务', ch: '第 9–12 章' },
      ];
      let idx = 0;
      const pills = h('div', { class: 'llm-row' });
      const grid = h('div', { class: 'llm-grid-2' });

      function render() {
        pills.innerHTML = '';
        stages.forEach((s, i) => {
          pills.appendChild(h('button', {
            type: 'button',
            class: `llm-btn llm-btn-sm ${i === idx ? 'is-active' : ''}`,
            onClick: () => { idx = i; render(); },
          }, s.name));
        });
        const s = stages[idx];
        grid.innerHTML = '';
        grid.append(
          h('div', { class: 'llm-panel' }, h('h5', {}, '数据与算力开销'), h('div', {}, `数据：${s.data}`), h('div', { style: { marginTop: '0.3rem', color: 'var(--toy-muted)' } }, `算力：${s.cost}`)),
          h('div', { class: 'llm-panel' }, h('h5', {}, `核心目标与产物（${s.ch}）`), h('div', {}, `目标：${s.goal}`), h('div', { style: { marginTop: '0.3rem', fontWeight: 700, color: 'var(--toy-success)' } }, `产物：${s.out}`))
        );
      }

      render();
      root.append(pills, grid);
    }
  );

  // Ch 02 Lab 1: BPE Merge Single-Step Debugger
  L.register(
    'ch02-bpe-stepper',
    {
      badge: 'Ch 02 · 算法单步调试',
      title: 'BPE 迭代合并单步调试器（Mini-BPE Stepper）',
      subtitle: '逐步执行最高频相邻对（Byte Pair）合并，直观观察序列如何压缩、词表如何增长。',
    },
    (root, { h }) => {
      const steps = [
        { title: 'Step 0 · 原始字符序列', tokens: ['l','o','w','_','l','o','w','e','r','_','l','o','w','e','s','t'], merge: '初始基础词表（无合并）', freq: '-' },
        { title: 'Step 1 · 合并 (l, o) → lo', tokens: ['lo','w','_','lo','w','e','r','_','lo','w','e','s','t'], merge: '(l, o) → [256: "lo"]', freq: '最高频 3 次' },
        { title: 'Step 2 · 合并 (lo, w) → low', tokens: ['low','_','low','e','r','_','low','e','s','t'], merge: '(lo, w) → [257: "low"]', freq: '最高频 3 次' },
        { title: 'Step 3 · 合并 (low, e) → lowe', tokens: ['low','_','lowe','r','_','lowe','s','t'], merge: '(low, e) → [258: "lowe"]', freq: '最高频 2 次' },
      ];
      let cur = 0;
      const dots = h('div', { class: 'llm-step-dots' });
      const tokRow = h('div', { class: 'llm-row' });
      const info = h('div', { class: 'llm-callout tone-success' });
      const nav = h('div', { class: 'llm-row' });

      function render() {
        dots.innerHTML = '';
        steps.forEach((s, i) => {
          dots.appendChild(h('button', {
            type: 'button',
            class: `llm-step-dot ${i === cur ? 'is-current' : i < cur ? 'is-done' : ''}`,
            onClick: () => { cur = i; render(); },
          }, `Step ${i}`));
        });
        const s = steps[cur];
        tokRow.innerHTML = '';
        s.tokens.forEach((t) => tokRow.appendChild(h('span', { class: 'llm-chip' }, t)));
        info.innerHTML = `<strong>${s.title}</strong> · 合并规则：<code>${s.merge}</code>（${s.freq}）· 当前序列长度：<strong>${s.tokens.length}</strong> tokens（较初始压缩 ${Math.round((1 - s.tokens.length / 16) * 100)}%）`;
        nav.innerHTML = '';
        nav.append(
          h('button', { type: 'button', class: 'llm-btn llm-btn-sm', disabled: cur === 0, onClick: () => { cur -= 1; render(); } }, '← 上一步'),
          h('button', { type: 'button', class: 'llm-btn llm-btn-primary llm-btn-sm', disabled: cur === steps.length - 1, onClick: () => { cur += 1; render(); } }, '执行下一步合并 →')
        );
      }

      render();
      root.append(dots, tokRow, info, nav);
    }
  );

  // Ch 02 Lab 2: Token Fertility & Context Cost Comparator
  L.register(
    'ch02-token-fertility-sim',
    {
      badge: 'Ch 02 · 编码效率对比',
      title: '词表大小与中英文 Token 压缩率对比器',
      subtitle: '对比小词表（英文偏置）与大词表（多语言优化，如 Qwen 150K）对中文、英文与代码序列长度的影响。',
    },
    (root, { h, slider, meter }) => {
      const state = { chars: 1000, vocabK: 150 };
      const enM = meter({ label: '英文文本估算 Token 数', value: 240, max: 1800, tone: 'success', suffix: ' tok' });
      const zhM = meter({ label: '中文文本估算 Token 数', value: 650, max: 1800, tone: 'accent', suffix: ' tok' });
      const codeM = meter({ label: 'Python 代码估算 Token 数', value: 340, max: 1800, tone: 'teal', suffix: ' tok' });
      const note = h('div', { class: 'llm-callout' });

      function update() {
        const factor = state.vocabK <= 32 ? 1.55 : state.vocabK <= 64 ? 1.18 : 0.85;
        const en = Math.round(state.chars * 0.25 * (0.9 + factor * 0.1));
        const zh = Math.round(state.chars * 0.72 * factor);
        const code = Math.round(state.chars * 0.34 * (0.85 + factor * 0.15));
        enM.update(en, 'success', `${en} tokens`);
        zhM.update(zh, zh > 1100 ? 'warn' : 'accent', `${zh} tokens`);
        codeM.update(code, 'teal', `${code} tokens`);
        note.innerHTML = state.vocabK <= 32
          ? '<strong>32K 英文偏置词表：</strong>大量汉字被拆成 2–3 个 UTF-8 字节 token，中文上下文吞吐与计费成本明显偏高。'
          : '<strong>大词表（100K–152K）：</strong>高频中文词组被合入单个 token，显著缩短序列长度，但 Embedding 参数表占用同步增加。';
      }

      const s1 = slider({ label: '输入字符数（Characters）', min: 200, max: 2000, step: 100, value: state.chars, onChange: (v) => { state.chars = v; update(); } });
      const s2 = slider({ label: '词表规模（Vocab Size）', min: 16, max: 160, step: 16, unit: 'K', value: state.vocabK, onChange: (v) => { state.vocabK = v; update(); } });

      update();
      root.append(h('div', { class: 'llm-grid-2' }, s1, s2), enM, zhM, codeM, note);
    }
  );

  // Ch 03 Lab 1: Causal Self-Attention Mask Simulator
  L.register(
    'ch03-causal-attention-lab',
    {
      badge: 'Ch 03 · 注意力掩码实验',
      title: '因果自注意力（Causal Mask）权重矩阵模拟器',
      subtitle: '切换“当前预测位置 t”，观察上三角 -∞ 掩码如何阻断未来信息并归一化注意力权重。',
    },
    (root, { h }) => {
      const toks = ['今天', '天气', '真', '不错'];
      const rawScores = [
        [2.4, 0.8, 0.4, 0.2],
        [1.1, 2.2, 0.9, 0.5],
        [0.6, 1.8, 2.0, 1.3],
        [0.4, 1.5, 1.9, 2.5],
      ];
      let queryRow = 2;
      const pills = h('div', { class: 'llm-row' });
      const matWrap = h('div', {});
      const note = h('div', { class: 'llm-callout tone-success' });

      function render() {
        pills.innerHTML = '';
        toks.forEach((tk, i) => {
          pills.appendChild(h('button', {
            type: 'button',
            class: `llm-btn llm-btn-sm ${i === queryRow ? 'is-active' : ''}`,
            onClick: () => { queryRow = i; render(); },
          }, `Query t=${i} ("${tk}")`));
        });

        const grid = h('div', { class: 'llm-matrix', style: { gridTemplateColumns: `80px repeat(${toks.length}, 1fr)` } });
        grid.appendChild(h('div', { class: 'llm-cell', style: { fontWeight: 700 } }, 'Q \\ K'));
        toks.forEach((tk, j) => grid.appendChild(h('div', { class: 'llm-cell', style: { fontWeight: 700 } }, `${j}:${tk}`)));

        rawScores.forEach((row, i) => {
          grid.appendChild(h('div', { class: 'llm-cell', style: { fontWeight: 700, background: i === queryRow ? 'var(--toy-accent-bg)' : '' } }, `${i}:${toks[i]}`));
          const valid = row.slice(0, i + 1).map((v) => Math.exp(v));
          const sum = valid.reduce((a, b) => a + b, 0);
          row.forEach((_, j) => {
            if (j > i) {
              grid.appendChild(h('div', { class: 'llm-cell', style: { opacity: '0.35', background: 'var(--toy-danger-bg)' } }, '−∞ (0.00)'));
            } else {
              const w = valid[j] / sum;
              grid.appendChild(h('div', {
                class: 'llm-cell',
                style: {
                  background: i === queryRow ? `rgba(2, 132, 199, ${0.15 + w * 0.55})` : 'var(--toy-bg-subtle)',
                  fontWeight: i === queryRow ? 700 : 400,
                },
              }, w.toFixed(2)));
            }
          });
        });

        matWrap.innerHTML = '';
        matWrap.appendChild(grid);
        note.innerHTML = `<strong>位置 t=${queryRow}（"${toks[queryRow]}"）</strong>只能关注位置 0..${queryRow}，右侧未来位置被置为 <code>-∞</code>，经 Softmax 后权重严格为 0。`;
      }

      render();
      root.append(pills, matWrap, note);
    }
  );

  // Ch 03 Lab 2: Transformer Parameter Count Calculator
  L.register(
    'ch03-param-calculator',
    {
      badge: 'Ch 03 · 参数量计算器',
      title: 'Mini-GPT / Transformer 参数量实时测算器',
      subtitle: '调节层数、隐藏维度与词表大小，拆分 Embedding、Attention 与 FFN 各自的参数占比。',
    },
    (root, { h, slider, meter }) => {
      const state = { nLayer: 6, dModel: 256, vocab: 4096 };
      const embM = meter({ label: 'Token Embedding 占比', value: 30, tone: 'accent' });
      const attnM = meter({ label: 'Multi-Head Attention 占比', value: 25, tone: 'teal' });
      const ffnM = meter({ label: 'Feed-Forward (MLP) 占比', value: 45, tone: 'warn' });
      const out = h('div', { class: 'llm-callout' });

      function update() {
        const emb = state.vocab * state.dModel;
        const attn = state.nLayer * (4 * state.dModel * state.dModel);
        const ffn = state.nLayer * (8 * state.dModel * state.dModel);
        const total = emb + attn + ffn;
        const fmt = (n) => (n >= 1e6 ? `${(n / 1e6).toFixed(2)}M` : `${(n / 1e3).toFixed(1)}K`);
        embM.update((emb / total) * 100, 'accent', `${fmt(emb)} (${Math.round((emb / total) * 100)}%)`);
        attnM.update((attn / total) * 100, 'teal', `${fmt(attn)} (${Math.round((attn / total) * 100)}%)`);
        ffnM.update((ffn / total) * 100, 'warn', `${fmt(ffn)} (${Math.round((ffn / total) * 100)}%)`);
        out.innerHTML = `<strong>总参数量 ≈ ${fmt(total)}</strong>（FP32 权重约 ${(total * 4 / 1024 / 1024).toFixed(1)} MB，FP16 约 ${(total * 2 / 1024 / 1024).toFixed(1)} MB）。深层网络中约 2/3 计算参数集中在 FFN（MLP）层。`;
      }

      const s1 = slider({ label: '层数 n_layer', min: 2, max: 24, value: state.nLayer, onChange: (v) => { state.nLayer = v; update(); } });
      const s2 = slider({ label: '隐藏维度 d_model', min: 64, max: 1024, step: 64, value: state.dModel, onChange: (v) => { state.dModel = v; update(); } });
      const s3 = slider({ label: '词表大小 vocab_size', min: 512, max: 32768, step: 512, value: state.vocab, onChange: (v) => { state.vocab = v; update(); } });

      update();
      root.append(h('div', { class: 'llm-grid-3' }, s1, s2, s3), embM, attnM, ffnM, out);
    }
  );

  // Ch 04 Lab 1: Cross-Entropy Loss & Perplexity Simulator
  L.register(
    'ch04-loss-lr-sim',
    {
      badge: 'Ch 04 · 预训练指标模拟',
      title: '交叉熵 Loss、困惑度（PPL）与学习率调度模拟器',
      subtitle: '调节预测正确 Token 的置信度与训练进度，理解 Loss = −log(p) 与 PPL = exp(Loss) 的直观含义。',
    },
    (root, { h, slider, meter }) => {
      const state = { prob: 0.25, progress: 35, maxLr: 3.0 };
      const pplM = meter({ label: '困惑度 Perplexity（等效猜词候选数）', value: 4, max: 50, tone: 'warn', suffix: '' });
      const lrM = meter({ label: 'Cosine 调度当前学习率（×1e-4）', value: 2.5, max: 10, tone: 'accent', suffix: 'e-4' });
      const out = h('div', { class: 'llm-callout' });

      function update() {
        const loss = -Math.log(Math.max(0.02, state.prob));
        const ppl = Math.exp(loss);
        const lr = state.progress < 10
          ? state.maxLr * (state.progress / 10)
          : state.maxLr * 0.5 * (1 + Math.cos(Math.PI * ((state.progress - 10) / 90)));
        pplM.update(Math.min(50, ppl), ppl <= 5 ? 'success' : ppl <= 15 ? 'warn' : 'danger', `PPL = ${ppl.toFixed(2)}`);
        lrM.update(lr, 'accent', `${lr.toFixed(2)}e-4`);
        const stage = state.progress < 10 ? 'Warmup 预热阶段（防止初期梯度震荡）' : 'Cosine 退火阶段（平滑收敛）';
        out.innerHTML = `<strong>Cross-Entropy Loss = ${loss.toFixed(3)}</strong>（正确词概率 ${(state.prob * 100).toFixed(0)}%）· 当前处于 <strong>${stage}</strong>。`;
      }

      const s1 = slider({ label: '正确下一词预测概率 p', min: 0.02, max: 0.95, step: 0.02, value: state.prob, onChange: (v) => { state.prob = v; update(); } });
      const s2 = slider({ label: '训练进度（Step %）', min: 0, max: 100, unit: '%', value: state.progress, onChange: (v) => { state.progress = v; update(); } });
      const s3 = slider({ label: '峰值学习率（×1e-4）', min: 0.5, max: 10, step: 0.5, value: state.maxLr, onChange: (v) => { state.maxLr = v; update(); } });

      update();
      root.append(h('div', { class: 'llm-grid-3' }, s1, s2, s3), h('div', { class: 'llm-grid-2' }, pplM, lrM), out);
    }
  );

  // Ch 04 Lab 2: Chinchilla Scaling Ratio Tuner
  L.register(
    'ch04-scaling-laws-lab',
    {
      badge: 'Ch 04 · 规模律测算',
      title: '参数量 vs. 训练 Token 配比诊断器（Chinchilla Scaling）',
      subtitle: '调节模型参数规模与训练 Token 数，检验模型是否处于“欠训练”或“过参数化”状态。',
    },
    (root, { h, slider }) => {
      const state = { paramsM: 10, tokensM: 200 };
      const out = h('div', { class: 'llm-callout' });

      function update() {
        const ratio = state.tokensM / Math.max(1, state.paramsM);
        const flops = 6 * state.paramsM * 1e6 * state.tokensM * 1e6;
        let label, tone;
        if (ratio < 8) { label = '严重欠训练（数据相对参数过少，易过拟合）'; tone = 'danger'; }
        else if (ratio <= 35) { label = 'Chinchilla 算力最优区间（约 20 Tokens / 参数）'; tone = 'success'; }
        else { label = '推理友好型“过训练”区间（小模型吃海量数据，如 Llama/Qwen）'; tone = 'accent'; }
        out.className = `llm-callout tone-${tone}`;
        out.innerHTML = `<strong>Token / Param 比例 = ${ratio.toFixed(1)} : 1</strong> · 状态：<strong>${label}</strong><br/>估算训练总计算量 C ≈ 6ND ≈ ${flops.toExponential(2)} FLOPs。`;
      }

      const s1 = slider({ label: '模型参数量 N（百万 M）', min: 1, max: 100, value: state.paramsM, unit: 'M', onChange: (v) => { state.paramsM = v; update(); } });
      const s2 = slider({ label: '训练数据量 D（百万 Tokens）', min: 10, max: 2000, step: 10, value: state.tokensM, unit: 'M', onChange: (v) => { state.tokensM = v; update(); } });

      update();
      root.append(h('div', { class: 'llm-grid-2' }, s1, s2), out);
    }
  );
})(window.LLMToys);
