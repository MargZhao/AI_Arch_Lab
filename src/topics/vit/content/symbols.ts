import { esc } from '../../../shared/diagram/viewer.ts'
import { model, type buildQwen } from '../models/qwen.ts'

type Entry = readonly [symbol: string, meaning: string]

const attention: Entry[] = [
  ['Q / K / V', 'Query、Key、Value。Q 和 K 决定注意力分数，V 提供被加权的特征。'],
  ['QKᵀ / PV', 'ᵀ 表示转置。QKᵀ 沿每头通道维计算分数，PV 沿 key token 维加权求和。这里 PV 的 P 是概率矩阵。'],
  ['[B, h, N, dₕ]', 'Head 激活的逻辑轴依次为 batch、head、token、每头通道。'],
  ['[B, h, N, N]', '分数或概率的最后两轴依次是 query token 和 key token。'],
  ['γ / β / ε', 'LayerNorm 的可训练缩放、偏置，以及加到方差上的稳定常量。'],
]

const weight: Entry = ['W / b', '算子框里的 W 和 b 是权重与偏置。Linear 的 W 按 [输出通道, 输入通道] 保存，Y = XWᵀ + b。']

function glossary(entries: Entry[]) {
  return `<h4>图中符号</h4><dl>${entries.map(([symbol, meaning]) =>
    `<div><dt><code>${esc(symbol)}</code></dt><dd>${esc(meaning)}</dd></div>`).join('')}</dl>`
}

export function standardSymbols(view: 'system' | 'overview' | 'block') {
  if (view === 'system') return glossary([
    ['B / T / C / H / W', '批大小、帧数、输入通道数、图像高度、图像宽度。'],
    ['P / T_p', '空间 patch 的边长与每个 temporal patch 包含的帧数。C × T_p × P² 是一个展平 patch 的输入长度。'],
    ['N / D', '视觉编码器的 token 数与每个 token 的隐藏维度。'],
    ['N′ / D_LLM', 'Merger 或 Projector 输出的视觉 token 数与 LLM 输入 embedding 宽度。′ 表示变换之后的量。'],
    ['[⋯]', '连线上的括号按顺序列出激活 Tensor 的逻辑轴。'],
  ])

  if (view === 'overview') return glossary([
    ['B / C / H / W', '批大小、颜色通道、高、宽。'],
    ['P / N_p / N / CLS', 'P 是 patch 边长，N_p 为纯 patch 数，N 为加入分类 token（CLS）后的序列长度。'],
    ['D / L / C_cls', '隐藏维度、编码块数和分类类别数。'],
    ['CLS 参数读取', '直接读取同一个可训练向量，广播到各张图并拼到序列首位。'],
    ['E_pos 位置查表', '按位置读取可训练表的对应行，第 0 行对应 CLS。B_pos 是位置表的 batch 广播轴。'],
    ['CLS + Position 的计算', '拼接后的 token 与位置向量逐元素相加，共 B × N × D 次加法。CLS 在后续 Self-Attention 中开始聚合图像信息。'],
    weight,
  ])

  return glossary([
    ['B / N / D', '批大小、序列 token 数、隐藏维度。示例的 N = 197 包含 196 个 patch 和一个 CLS。'],
    ['h / dₕ / D_ff', 'Attention Head 数、每头通道数（D ÷ h）、FFN 中间维度。'],
    ...attention,
    weight,
  ])
}

export function qwenSymbols(level: number, graph: ReturnType<typeof buildQwen>) {
  const { N } = graph.geometry
  const hidden = model.hidden
  const headDim = hidden / model.heads
  const tokens: Entry = ['N / D', `当前单图有 N = ${N} 个视觉 patch token，每个 token 的隐藏维度 D = ${hidden}。`]
  if (level === 0) return glossary([
    ['grid [T_g, H_g, W_g]', '时间、空间高、空间宽的 patch 网格。三个轴的乘积为 N。'],
    ['C / T_p / P_h / P_w / K_patch', '输入通道数、每个 temporal patch 的帧数、patch 高和宽，以及这四个维度相乘得到的展平输入宽度。'],
    ['N / D / L', '视觉 patch token 数、隐藏维度和编码层数。'],
    ['N′ / D_merge / D_LLM', '合并后的 token 数、将相邻 patch 拼接后的通道宽度，以及最终的 LLM 输入宽度。'],
    ['E / N_pos', 'E 是可训练的绝对位置表，N_pos 是表长。Position Lookup + Interp 先查四个邻点，再加权插值。Position Add 把插值结果加到 Patch Conv3d 输出。'],
    ['cos / sin', '依据行列坐标计算的 2D RoPE 旋转系数，供各层 Q/K 使用。'],
    weight,
  ])

  return glossary([
    tokens,
    ['B / h / dₕ / D_ff', `单图 Attention 张量的前导轴 B = 1。Head 数 h = ${model.heads}，每头通道数 dₕ = ${headDim}，FFN 中间维度 D_ff = ${model.ff}。`],
    ['cos / sin', '2D RoPE 生成的旋转系数，沿 head 轴广播后应用于 Q 和 K。V 走旁路。'],
    ['N_q / N_k / R', 'Query 与 key 的 token 数。R 是规约保留的单元素轴。'],
    ...attention,
    weight,
  ])
}
