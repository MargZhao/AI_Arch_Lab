import type { MappingOptions } from '../../../shared/mapping/explorer.ts'

export const mappingOptions:MappingOptions={
  definitions:{
    patch:['Patch Embedding','模型 Batch A × Latent Token N','输出隐藏维 D','C × p²，展平 Conv2d','Wᵀ'],
    'time.fc1':['Timestep Linear 1','模型 Batch A','隐藏维 D','正弦特征 F_t','Wᵀ'],
    'time.fc2':['Timestep Linear 2','模型 Batch A','隐藏维 D','隐藏维 D','Wᵀ'],
    mod:['adaLN Projection','模型 Batch A；每个样本一次','六个条件向量 6D','条件维 D','Wᵀ'],
    qkv:['QKV Projection','模型 Batch A × Latent Token N','Q/K/V 拼接 3D','输入隐藏维 D','Wᵀ'],
    qk:['QKᵀ','每头 query 数','每头 key 数','每头隐藏维 dₕ','Kᵀ'],
    pv:['PV','每头 query 数','每头 value 宽度 dₕ','key token 数','V'],
    proj:['Attention Output','模型 Batch A × Latent Token N','输出隐藏维 D','合并全部 Head 后的 D','Wᵀ'],
    fc1:['MLP Linear 1','模型 Batch A × Latent Token N','扩展维 D_ff','隐藏维 D','Wᵀ'],
    fc2:['MLP Linear 2','模型 Batch A × Latent Token N','隐藏维 D','扩展维 D_ff','Wᵀ'],
    'final.mod':['Final adaLN Projection','模型 Batch A','Shift 与 Scale 的 2D','条件维 D','Wᵀ'],
    'final.linear':['Final Projection','模型 Batch A × Latent Token N','p² × 输出通道，受 learn_sigma 影响','输入隐藏维 D','Wᵀ']
  },
  operatorId:(key,layer)=>key==='patch'||key.includes('.')?key:'b'+layer+'.'+key,
  groupDescription:groups=>'A × h = '+groups+' 个 batch/head 矩阵组依次占用同一 MMP。图显示单组，所有组均计入 MAC 和周期。',
  imageLimits:{min:32,max:1024}
}

