import { mountExplorer as mountShared, type MappingOptions } from '../../../shared/mapping/explorer.ts'
const definitions = {
  patch: ['Patch Embedding','输入 patch 数','卷积输出通道','C × T_p × P_h × P_w，展平 Conv3d kernel','Wᵀ'],
  qkv: ['QKV Projection','进入 block 的视觉 token 数','Q、K、V 拼接后的 3 × D','输入隐藏维 D','Wᵀ'],
  qk: ['QKᵀ','每头 query token 数','每头 key token 数','每头隐藏维 dₕ','Kᵀ'],
  pv: ['PV','每头 query token 数','每头 value 通道数 dₕ','被规约的 key token 数','V'],
  proj: ['Output Projection','视觉 token 数','输出隐藏维 D','拼接全部 Head 后的隐藏维 D','Wᵀ'],
  fc1: ['MLP Up Projection','视觉 token 数','MLP 扩展维 D_ff','输入隐藏维 D','Wᵀ'],
  fc2: ['MLP Down Projection','视觉 token 数','输出隐藏维 D','输入扩展维 D_ff','Wᵀ'],
  'merge.fc1': ['Patch Merger · Linear 1','合并后的视觉 token 数','合并通道维 D_merge','四个 patch 拼接后的宽度 D_merge','Wᵀ'],
  'merge.fc2': ['Patch Merger · Linear 2','合并后的视觉 token 数','LLM 输入维 D_LLM','合并通道维 D_merge','Wᵀ']
} as const
const options:MappingOptions={
  definitions,
  operatorId:(key,layer)=>key==='patch'||key.startsWith('merge.')?key:'b'+layer+'.'+key,
  groupDescription:groups=>'Attention 的 '+groups+' 个 Head 逐头占用同一 MMP。图形展示单头，MAC 与周期均乘 '+groups+'。'
}
export function mountExplorer(host:HTMLElement,actions:Parameters<typeof mountShared>[1]){
  return mountShared(host,actions,options)
}