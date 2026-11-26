/* ==========================================================================
   Part 2 Interactive Labs (Chapters 05–08) — 微调实战与对齐
   ========================================================================== */
(function (L) {
  'use strict';

  // Ch 05 Lab 1: SFT Chat Template & Assistant-Only Loss Masking Debugger
  L.register(
    'ch05-chat-template-mask',
    {
      badge: 'Ch 05 · Loss 掩码调试',
      title: 'SFT 对话模板与 Assistant-Only Loss Mask 调试器',
      subtitle: '对比“全序列算 Loss”与“仅对 Assistant 回答算 Loss（label = -100 屏蔽 Prompt）”的区别。',
    },
    (root, { h }) => {
      const segments = [
        { role: 'system', text: '<|im_start|>system\nYou are a helpful assistant.<|im_end|>' },
        { role: 'user', text: '<|im_start|>user\n用一句话解释什么是 LoRA。<|im_end|>' },
        { role: 'assistant', text: '<|im_start|>assistant\nLoRA 通过冻结原权重并训练低秩旁路矩阵来大幅降低微调成本。<|im_end|>' },
      ];
      let maskPrompt = true;
      const btnRow = h('div', { class: 'llm-row' });
      const view = h('div', { style: { display: 'flex', flexDirection: 'column', gap: '0.5rem' } });
      const note = h('div', { class: 'llm-callout' });

      function render() {
        btnRow.innerHTML = '';
        btnRow.append(
          h('button', { type: 'button', class: `llm-btn llm-btn-sm ${maskPrompt ? 'is-active' : ''}`, onClick: () => { maskPrompt = true; render(); } }, '✓ 仅对 Assistant 算 Loss（推荐）'),
          h('button', { type: 'button', class: `llm-btn llm-btn-sm ${!maskPrompt ? 'is-active' : ''}`, onClick: () => { maskPrompt = false; render(); } }, '✗ 全序列算 Loss（未屏蔽 Prompt）')
        );
        view.innerHTML = '';
        segments.forEach((seg) => {
          const active = !maskPrompt || seg.role === 'assistant';
          view.appendChild(h('div', {
            class: 'llm-panel',
            style: { borderLeft: `4px solid ${active ? 'var(--toy-success)' : 'var(--toy-border)'}`, opacity: active ? '1' : '0.55' },
          },
            h('div', { style: { fontSize: '0.78rem', fontWeight: 700, color: active ? 'var(--toy-success)' : 'var(--toy-muted)' } },
              `${seg.role.toUpperCase()} · ${active ? '参与梯度回传（计算 Cross-Entropy）' : 'label = -100（忽略不计 Loss）'}`
            ),
            h('pre', { class: 'llm-pre', style: { marginTop: '0.35rem' } }, seg.text)
          ));
        });
        note.className = `llm-callout tone-${maskPrompt ? 'success' : 'warn'}`;
        note.innerHTML = maskPrompt
          ? '<strong>标准 SFT 做法：</strong>将 System 与 User 部分的 label 设为 <code>-100</code>，模型把全部容量用于学习“如何作答”，而不是背诵用户提问。'
          : '<strong>风险提示：</strong>对长 Prompt 计算 Loss 会稀释回答权重，甚至让模型在推理时习惯性自己继续编造下一轮 User 提问。';
      }

      render();
      root.append(btnRow, view, note);
    }
  );

  // Ch 05 Lab 2: SFT Overfitting & Catastrophic Forgetting Simulator
  L.register(
    'ch05-sft-overfit-sim',
    {
      badge: 'Ch 05 · 过拟合模拟',
      title: 'SFT 轮数、学习率与灾难性遗忘模拟器',
      subtitle: '调节 Epoch 数与学习率，观察目标任务贴合度与通用能力保留度之间的拉锯。',
    },
    (root, { h, slider, meter }) => {
      const state = { epochs: 3, lrScale: 2, dataDiversity: 70 };
      const taskM = meter({ label: '目标格式/任务贴合度', value: 82, tone: 'success' });
      const genM = meter({ label: '通用能力保留度（抗遗忘）', value: 80, tone: 'accent' });
      const out = h('div', { class: 'llm-callout' });

      function update() {
        const push = state.epochs * state.lrScale;
        const task = Math.min(98, Math.max(25, Math.round(45 + push * 7.5 - Math.max(0, push - 18) * 1.5)));
        const gen = Math.max(12, Math.min(98, Math.round(98 - push * 2.6 + (state.dataDiversity - 50) * 0.35)));
        taskM.update(task, task >= 70 ? 'success' : 'warn');
        genM.update(gen, gen >= 70 ? 'success' : gen >= 45 ? 'warn' : 'danger');
        out.className = `llm-callout tone-${gen < 50 ? 'danger' : task >= 75 && gen >= 70 ? 'success' : 'warn'}`;
        out.innerHTML = gen < 50
          ? '<strong>灾难性遗忘预警：</strong>Epoch 过多或学习率过高，模型死记硬背微调集，通用推理与对话流畅度显著退化。'
          : '<strong>健康 SFT 区间：</strong>通常 2–3 个 Epoch 配合较低学习率（1e-5 ~ 5e-5）及一定通用数据配比，既学会格式又保留原有知识。';
      }

      const s1 = slider({ label: '训练轮数 Epochs', min: 1, max: 12, value: state.epochs, onChange: (v) => { state.epochs = v; update(); } });
      const s2 = slider({ label: '学习率倍率（×1e-5）', min: 1, max: 10, value: state.lrScale, onChange: (v) => { state.lrScale = v; update(); } });
      const s3 = slider({ label: '数据多样性（Diversity）', min: 10, max: 100, unit: '%', value: state.dataDiversity, onChange: (v) => { state.dataDiversity = v; update(); } });

      update();
      root.append(h('div', { class: 'llm-grid-3' }, s1, s2, s3), h('div', { class: 'llm-grid-2' }, taskM, genM), out);
    }
  );

  // Ch 06 Lab 1: LoRA Rank r, Alpha & Trainable Parameter Ratio Calculator
  L.register(
    'ch06-lora-rank-calc',
    {
      badge: 'Ch 06 · 低秩参数计算器',
      title: 'LoRA 秩 r、缩放 α 与可训练参数比例计算器',
      subtitle: '调节隐藏维度 d、秩 r 与 α，实时查看单层矩阵参数压缩比与实际缩放系数 α/r。',
    },
    (root, { h, slider, meter }) => {
      const state = { d: 4096, r: 16, alpha: 32 };
      const ratioM = meter({ label: 'LoRA 可训练参数占比（相对原矩阵 d×d）', value: 0.8, max: 10, tone: 'success', suffix: '%' });
      const out = h('div', { class: 'llm-callout tone-success' });

      function update() {
        const orig = state.d * state.d;
        const lora = 2 * state.d * state.r;
        const pct = (lora / orig) * 100;
        const scale = (state.alpha / state.r).toFixed(2);
        ratioM.update(Math.min(10, pct), pct <= 2 ? 'success' : pct <= 5 ? 'accent' : 'warn', `${pct.toFixed(2)}%`);
        out.innerHTML = `<strong>原权重 W₀ = ${(orig / 1e6).toFixed(2)}M 参数 · LoRA (A+B) = ${(lora / 1e3).toFixed(1)}K 参数</strong>（压缩 <strong>${Math.round(orig / lora)}×</strong>）· 实际旁路缩放系数 <code>α/r = ${scale}</code>。`;
      }

      const s1 = slider({ label: '层维度 d（如 7B 模型为 4096）', min: 512, max: 4096, step: 512, value: state.d, onChange: (v) => { state.d = v; update(); } });
      const s2 = slider({ label: '低秩 r（Rank）', min: 4, max: 128, step: 4, value: state.r, onChange: (v) => { state.r = v; update(); } });
      const s3 = slider({ label: '缩放因子 lora_alpha', min: 8, max: 128, step: 8, value: state.alpha, onChange: (v) => { state.alpha = v; update(); } });

      update();
      root.append(h('div', { class: 'llm-grid-3' }, s1, s2, s3), ratioM, out);
    }
  );

  // Ch 06 Lab 2: LoRA Target Modules Strategy Comparator
  L.register(
    'ch06-lora-target-modules',
    {
      badge: 'Ch 06 · 挂载策略对比',
      title: 'LoRA Target Modules 挂载策略对比器',
      subtitle: '对比仅挂载 q/v、全部注意力层（q/k/v/o）与全线性层（+MLP）的显存与效果权衡。',
    },
    (root, { h }) => {
      const strategies = [
        { name: '仅 Attention (q_proj, v_proj)', ratio: '~0.15%', vram: '最低', quality: '轻量风格迁移 / 格式微调够用', rec: '显存极度紧张或快速验证首选' },
        { name: '完整 Attention (q, k, v, o)', ratio: '~0.30%', vram: '低', quality: '指令遵循与上下文聚焦明显更稳', rec: '常规 SFT 性价比平衡点' },
        { name: '全线性层 (+ gate, up, down)', ratio: '~0.85%', vram: '中等（仍远低于全参）', quality: '最接近全参数微调效果（QLoRA 论文推荐）', rec: '知识/代码/推理等复杂任务首选' },
      ];
      let idx = 2;
      const pills = h('div', { class: 'llm-row' });
      const grid = h('div', { class: 'llm-grid-2' });

      function render() {
        pills.innerHTML = '';
        strategies.forEach((s, i) => {
          pills.appendChild(h('button', { type: 'button', class: `llm-btn llm-btn-sm ${i === idx ? 'is-active' : ''}`, onClick: () => { idx = i; render(); } }, s.name));
        });
        const s = strategies[idx];
        grid.innerHTML = '';
        grid.append(
          h('div', { class: 'llm-panel' }, h('h5', {}, '参数占比与显存'), h('div', {}, `可训练参数：${s.ratio}`), h('div', { style: { marginTop: '0.25rem' } }, `显存压力：${s.vram}`)),
          h('div', { class: 'llm-panel' }, h('h5', { style: { color: 'var(--toy-success)' } }, '适用场景与效果'), h('div', {}, s.quality), h('div', { style: { marginTop: '0.25rem', fontWeight: 600 } }, `建议：${s.rec}`))
        );
      }

      render();
      root.append(pills, grid);
    }
  );

  // Ch 07 Lab 1: 7B/14B Full FT vs LoRA vs QLoRA VRAM Budget Simulator
  L.register(
    'ch07-vram-budget-sim',
    {
      badge: 'Ch 07 · 显存预算模拟',
      title: 'Full FT vs. LoRA vs. QLoRA 显存预算实时模拟器',
      subtitle: '选择模型参数量与 GPU 显存上限，直观看清为何 24GB 消费级显卡能微调 7B–14B 模型。',
    },
    (root, { h, slider, meter }) => {
      const state = { paramsB: 7, gpuGb: 24 };
      const fullM = meter({ label: '全参数微调（FP16 + AdamW 优化器状态）', value: 112, max: 160, tone: 'danger', suffix: ' GB' });
      const loraM = meter({ label: '标准 LoRA（FP16 基座 + 低秩梯度）', value: 18, max: 160, tone: 'warn', suffix: ' GB' });
      const qloraM = meter({ label: 'QLoRA（4-bit NF4 + 双量化 + 梯度检查点）', value: 7.5, max: 160, tone: 'success', suffix: ' GB' });
      const out = h('div', { class: 'llm-callout' });

      function update() {
        const full = state.paramsB * 16; // ~16 bytes/param (FP16 weights + grads + FP32 Adam)
        const lora = state.paramsB * 2.4 + 2.0;
        const qlora = state.paramsB * 0.65 + 2.5;
        const maxScale = Math.max(120, full);
        fullM.update((full / maxScale) * 160, full <= state.gpuGb ? 'success' : 'danger', `${full.toFixed(1)} GB ${full <= state.gpuGb ? '✓ 可跑' : '× OOM'}`);
        loraM.update((lora / maxScale) * 160, lora <= state.gpuGb ? 'success' : 'danger', `${lora.toFixed(1)} GB ${lora <= state.gpuGb ? '✓ 可跑' : '× OOM'}`);
        qloraM.update((qlora / maxScale) * 160, qlora <= state.gpuGb ? 'success' : 'danger', `${qlora.toFixed(1)} GB ${qlora <= state.gpuGb ? '✓ 可跑' : '× OOM'}`);
        out.className = `llm-callout tone-${qlora <= state.gpuGb ? 'success' : 'danger'}`;
        out.innerHTML = qlora <= state.gpuGb
          ? `<strong>在 ${state.gpuGb} GB 显卡上：</strong>QLoRA 仅需约 <strong>${qlora.toFixed(1)} GB</strong>（含激活值余量），相比全参数微调节省 <strong>${Math.round((1 - qlora / full) * 100)}%</strong> 显存。`
          : `<strong>显存不足：</strong>${state.paramsB}B 模型即便用 QLoRA 也需约 ${qlora.toFixed(1)} GB，超过当前 ${state.gpuGb} GB 卡显存，需换大卡或开启 CPU Offload。`;
      }

      const s1 = slider({ label: '模型规模（Billion Params）', min: 1, max: 32, value: state.paramsB, unit: 'B', onChange: (v) => { state.paramsB = v; update(); } });
      const s2 = slider({ label: '单卡显存上限（VRAM）', min: 8, max: 80, step: 8, value: state.gpuGb, unit: ' GB', onChange: (v) => { state.gpuGb = v; update(); } });

      update();
      root.append(h('div', { class: 'llm-grid-2' }, s1, s2), fullM, loraM, qloraM, out);
    }
  );

  // Ch 07 Lab 2: Quantization Precision & Compression Explorer
  L.register(
    'ch07-nf4-quant-lab',
    {
      badge: 'Ch 07 · 量化精度对比',
      title: 'FP32 / BF16 / INT8 / NF4 量化精度与体积对比器',
      subtitle: '理解为什么正态分布感知的 4-bit NF4 能在 4× 压缩下几乎不掉点。',
    },
    (root, { h }) => {
      const fmts = [
        { name: 'FP32', bits: 32, gb7b: '28.0 GB', levels: '42.9 亿级', note: '全精度基准，训练优化器主副本常用，推理显存浪费严重。' },
        { name: 'BF16 / FP16', bits: 16, gb7b: '14.0 GB', levels: '65,536 级', note: '现代训练与推理默认半精度，BF16 指数范围大，不易溢出。' },
        { name: 'INT8', bits: 8, gb7b: '7.0 GB', levels: '256 级均匀量化', note: '体积减半；若存在异常值（Outlier），均匀分桶会有精度损失。' },
        { name: 'NF4 (NormalFloat4)', bits: 4, gb7b: '3.8 GB', levels: '16 级正态分位点', note: '专为正态分布神经网络权重设计，信息论最优 4-bit 表示，QLoRA 核心基石。' },
      ];
      let idx = 3;
      const pills = h('div', { class: 'llm-row' });
      const box = h('div', { class: 'llm-panel' });

      function render() {
        pills.innerHTML = '';
        fmts.forEach((f, i) => {
          pills.appendChild(h('button', { type: 'button', class: `llm-btn llm-btn-sm ${i === idx ? 'is-active' : ''}`, onClick: () => { idx = i; render(); } }, f.name));
        });
        const f = fmts[idx];
        box.innerHTML = '';
        box.append(
          h('h5', {}, `${f.name} · ${f.bits}-bit · 7B 模型权重约 ${f.gb7b}`),
          h('div', { style: { fontWeight: 600, marginBottom: '0.35rem' } }, `离散表示级别：${f.levels}`),
          h('div', { class: 'llm-callout tone-success' }, f.note)
        );
      }

      render();
      root.append(pills, box);
    }
  );

  // Ch 08 Lab 1: DPO Implicit Reward Margin & Beta Simulator
  L.register(
    'ch08-dpo-loss-sim',
    {
      badge: 'Ch 08 · 损失函数模拟',
      title: 'DPO 隐式奖励差与 β 系数实时模拟器',
      subtitle: '调节 Chosen/Rejected 对数概率增量与 β，实时计算 DPO Loss = −log σ(β·Δ) 与梯度推动力。',
    },
    (root, { h, slider, meter }) => {
      const state = { chosenDelta: 1.5, rejectedDelta: -1.0, beta: 0.2 };
      const sigM = meter({ label: '偏好胜率 σ(β·Δ)', value: 62, tone: 'success' });
      const lossM = meter({ label: 'DPO Loss（越低越好）', value: 47, max: 300, tone: 'accent', suffix: '' });
      const out = h('div', { class: 'llm-callout' });

      function update() {
        const margin = state.chosenDelta - state.rejectedDelta;
        const scaled = state.beta * margin;
        const sig = 1 / (1 + Math.exp(-scaled));
        const loss = -Math.log(Math.max(1e-6, sig));
        sigM.update(sig * 100, sig >= 0.65 ? 'success' : sig >= 0.5 ? 'warn' : 'danger', `${(sig * 100).toFixed(1)}%`);
        lossM.update(Math.min(300, loss * 100), loss <= 0.5 ? 'success' : loss <= 1.0 ? 'warn' : 'danger', loss.toFixed(3));
        out.className = `llm-callout tone-${margin > 0 ? 'success' : 'danger'}`;
        out.innerHTML = `<strong>隐式奖励差 Δ = ${margin.toFixed(2)}</strong> · 缩放后 <code>β·Δ = ${scaled.toFixed(2)}</code> · 梯度权重 <code>(1 − σ) = ${(1 - sig).toFixed(2)}</code>（模型越判错，梯度惩罚越大）。`;
      }

      const s1 = slider({ label: 'Chosen 相对增量 log(π_θ/π_ref)_w', min: -3, max: 5, step: 0.2, value: state.chosenDelta, onChange: (v) => { state.chosenDelta = v; update(); } });
      const s2 = slider({ label: 'Rejected 相对增量 log(π_θ/π_ref)_l', min: -5, max: 3, step: 0.2, value: state.rejectedDelta, onChange: (v) => { state.rejectedDelta = v; update(); } });
      const s3 = slider({ label: 'KL 约束系数 β', min: 0.05, max: 1.0, step: 0.05, value: state.beta, onChange: (v) => { state.beta = v; update(); } });

      update();
      root.append(h('div', { class: 'llm-grid-3' }, s1, s2, s3), h('div', { class: 'llm-grid-2' }, sigM, lossM), out);
    }
  );

  // Ch 08 Lab 2: SFT vs RLHF vs DPO Architecture Comparator
  L.register(
    'ch08-rlhf-vs-dpo',
    {
      badge: 'Ch 08 · 对齐方案对比',
      title: 'SFT vs. RLHF (PPO) vs. DPO 工程复杂度对比器',
      subtitle: '对比三种后训练范式所需的模型数量、显存压力、训练稳定性与适用边界。',
    },
    (root, { h }) => {
      const items = [
        { name: '仅 SFT', models: '1 个模型（Policy）', data: '正样本问答对', stability: '极高', limit: '只能学“好例子长什么样”，无法显式惩罚“看似流畅的坏回答”。' },
        { name: 'RLHF (PPO)', models: '4 个模型（Policy + Ref + Reward + Critic）', data: '偏好对 + 在线采样', stability: '较低（超参敏感）', limit: '在线探索上限高，但显存占用与调参复杂度极高。' },
        { name: 'DPO', models: '2 个模型（Policy + 冻结 Ref，LoRA 下可共享权重）', data: '离线偏好对 (x, y_w, y_l)', stability: '高（监督式交叉熵）', limit: '单卡可跑、稳定高效；但高度依赖离线偏好对质量与分布覆盖。' },
      ];
      let idx = 2;
      const pills = h('div', { class: 'llm-row' });
      const grid = h('div', { class: 'llm-grid-2' });

      function render() {
        pills.innerHTML = '';
        items.forEach((it, i) => {
          pills.appendChild(h('button', { type: 'button', class: `llm-btn llm-btn-sm ${i === idx ? 'is-active' : ''}`, onClick: () => { idx = i; render(); } }, it.name));
        });
        const it = items[idx];
        grid.innerHTML = '';
        grid.append(
          h('div', { class: 'llm-panel' }, h('h5', {}, '训练开销与数据'), h('div', {}, `常驻模型：${it.models}`), h('div', { style: { marginTop: '0.25rem' } }, `所需数据：${it.data}`), h('div', { style: { marginTop: '0.25rem' } }, `稳定性：${it.stability}`)),
          h('div', { class: 'llm-panel' }, h('h5', {}, '工程边界'), h('div', {}, it.limit))
        );
      }

      render();
      root.append(pills, grid);
    }
  );
})(window.LLMToys);
