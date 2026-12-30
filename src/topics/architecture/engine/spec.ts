export type Origin='teaching_analytical'|'teaching_simulation'|'zigzag_real'|'derived_visualization'
export type CaseId='gemm'|'conv'|'qk'
export type Operand='I'|'W'|'O'
export const operands:Operand[]=['I','W','O']
export type Shape=Record<string,number>
export interface WorkloadSpec {
  id:CaseId
  title:string
  extents:Shape
  tensorDims:Record<Operand,string[]>
  equation:string
  indexRelations:Record<string,readonly [string,number,string,number]>
  defaults:string[]
  reduction:string[]
}
export interface HardwareSpec {
  axes:number[]
  sram:number
  read:number
  write:number
  readPorts:number
  writePorts:number
  rwPorts:number
  macEnergy:number
  readEnergy:number
  writeEnergy:number
  served:boolean[]
  shared:boolean
  pingPong:boolean
  bits:Record<Operand| 'OFinal',number>
}
export interface LoopFactor {dim:string; size:number}
export interface MappingSpec { axes:LoopFactor[][]; order:LoopFactor[]; even:boolean }
export interface SourceReference {path:string; line:string; symbol:string; summary:string}
export interface ExperimentMetadata {schema:number; commit:string; python:string; dependencies:Record<string,string>; command:string}
export const cases:Record<CaseId,WorkloadSpec>={
  gemm:{id:'gemm',title:'Tiny GEMM',extents:{M:4,N:4,K:8},
    tensorDims:{I:['M','K'],W:['K','N'],O:['M','N']}, equation:'O[m][n]+=I[m][k]*W[k][n]',
    indexRelations:{},defaults:['M','N','K'],reduction:['K']},
  conv:{id:'conv',title:'Conv2D',extents:{B:1,K:4,C:2,OY:4,OX:4,FY:3,FX:3},
    tensorDims:{I:['B','C','IY','IX'],W:['K','C','FY','FX'],O:['B','K','OY','OX']},
    equation:'O[b][k][oy][ox]+=I[b][c][iy][ix]*W[k][c][fy][fx]',
    indexRelations:{IY:['OY',1,'FY',1],IX:['OX',1,'FX',1]},defaults:['OY','K','C'],reduction:['C','FY','FX']},
  qk:{id:'qk',title:'Attention QK',extents:{H:2,M:4,N:4,D:8},
    tensorDims:{I:['H','M','D'],W:['H','N','D'],O:['H','M','N']}, equation:'O[h][m][n]+=I[h][m][d]*W[h][n][d]',
    indexRelations:{},defaults:['M','N','D'],reduction:['D']}
}
export const defaultHardware:HardwareSpec={
  axes:[2,2,2],sram:640,read:32,write:32,readPorts:1,writePorts:1,rwPorts:0,
  macEnergy:.04,readEnergy:.5,writeEnergy:.75,served:[true,true,true],shared:true,pingPong:false,
  bits:{I:8,W:8,O:32,OFinal:8}
}
export const product=(values:Iterable<number>)=>Array.from(values).reduce((a,b)=>a*b,1)
export const sum=(values:Iterable<number>)=>Array.from(values).reduce((a,b)=>a+b,0)
export const unitShape=(w:WorkloadSpec)=>Object.fromEntries(Object.keys(w.extents).map(d=>[d,1]))
export function tensorExtent(w:WorkloadSpec,operand:Operand,dims:Shape=w.extents){
  return w.tensorDims[operand].map(d=>{
    const r=w.indexRelations[d]
    return r?(dims[r[0]]-1)*r[1]+(dims[r[2]]-1)*r[3]+1:dims[d]
  })
}
export function relevance(w:WorkloadSpec,operand:Operand,dim:string){
  if(w.tensorDims[operand].includes(dim))return 'R'
  return w.tensorDims[operand].some(x=>{
    const t=w.indexRelations[x]
    return t&&(t[0]===dim||t[2]===dim)
  })?'PR':'IR'
}
export function tensorIndex(w:WorkloadSpec,op:Operand,element:Shape){
  return w.tensorDims[op].map(d=>{
    const r=w.indexRelations[d]
    return r?element[r[0]]*r[1]+element[r[2]]*r[3]:element[d]
  })
}

export function hardwareConfig(hw:HardwareSpec){
  const dimensions=hw.axes.map((_,i)=>'D'+(i+1))
  const served=dimensions.filter((_,i)=>hw.served[i])
  const copies=product(hw.axes.filter((_,i)=>!hw.served[i]))
  const group=['I1','I2','O']
  function buildMemory(ops:string[],size:number,axis:string[],outer=false){
    const portTypes=[
      {prefix:'r',type:'read',count:outer?1:hw.readPorts,bw:hw.read,directions:['tl','th']},
      {prefix:'w',type:'write',count:outer?1:hw.writePorts,bw:hw.write,directions:['fh','fl']},
      {prefix:'rw',type:'read_write',count:outer?0:hw.rwPorts,bw:Math.min(hw.read,hw.write),directions:['tl','th','fh','fl']},
    ]
    const ports=portTypes.flatMap(t=>Array.from({length:t.count},(_,i)=>({
      name:t.prefix+'_port_'+(i+1),type:t.type,bandwidth_min:Math.min(8,t.bw),bandwidth_max:t.bw,allocation:[] as string[],
    })))
    for(const [i,op] of ops.entries())for(const [j,key] of ['tl','th','fh','fl'].entries()){
      const suitable=ports.filter(port=>portTypes.find(t=>t.type===port.type)!.directions.includes(key))
      suitable[(i+j)%suitable.length].allocation.push(op+', '+key)
    }
    return {size,r_cost:hw.readEnergy,w_cost:hw.writeEnergy,area:0,latency:1,operands:ops,
      ports:ports.filter(p=>p.allocation.length),served_dimensions:axis,force_double_buffering:!outer&&hw.pingPong}
  }
  const bank=Math.floor(hw.sram/copies)
  const local=hw.shared?{sram:buildMemory(group,bank,served)}:
    Object.fromEntries(group.map(op=>['sram_'+op.toLowerCase(),buildMemory([op],Math.floor(bank/3),served)]))
  return {name:'lab_array',memories:{...local,dram:buildMemory(group,2**24,dimensions,true)},
    operational_array:{input_precision:[hw.bits.I,hw.bits.W],unit_energy:hw.macEnergy,unit_area:1,dimensions,sizes:hw.axes}}
}
