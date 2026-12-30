import assert from 'node:assert/strict'
import { test } from 'node:test'
import { buildModel,defaults,modelIds } from '../src/topics/cnn/models/registry.ts'
import { convolution,depthwiseCycles,tileFootprint } from '../src/topics/cnn/models/conv.ts'
import { defaultHardware,usesResource } from '../src/shared/trace/schedule.ts'
import { peakMacs } from '../src/shared/trace/gemm.ts'
import { budgetPartition,criticalPath,lifetime,modelSchedule,totals,traffic } from '../src/topics/cnn/models/stats.ts'
import { modelDiagram } from '../src/topics/cnn/diagram.ts'
import { scTiles } from '../src/topics/cnn/models/restoration.ts'
import { terms,windowGroups } from '../src/topics/cnn/playground/sample.ts'

const cases={
  resnet:[[1,1000],25557032,4089184256],
  mobile:[[1,1000],5483032,216589760],
  yolo:[[1,84,8400],3157200,4371993600],
  nafnet:[[1,3,256,256],115982915,63236423680],
  swin:[[1,1000],28288354,4490566656],
  scunet:[[1,3,256,256],17946072,78743863296]
}
const hardware={bits:8,weightBits:8,sram:1024*1024,bandwidth:64,agu:32,finite:false,packDepthwise:true,split:'shared',share:.5,branch:defaultHardware,layout:'AGU',vector:'VSP',special:'SFU'}
test('all default CNN model outputs, published parameter references and modeled MAC baselines',()=>{
  for(const id of modelIds){
    const graph=buildModel(id),report=totals(graph),[output,p,c]=cases[id]
    assert.deepEqual(graph.tensors.get(graph.output).shape,output,id)
    assert.equal(report.params,p,id)
    assert.equal(report.mac,c,id)
    assert.equal([...report.stages.values()].reduce((a,b)=>a+b),report.mac,id)
    const available=new Set(graph.external.map(t=>t.id))
    for(const op of graph.ops){
      assert.ok(op.inputs.every(key=>available.has(key)),op.id)
      for(const t of op.outputs){assert.ok(!available.has(t.id),t.id);available.add(t.id)}
    }
  }
  const res=buildModel('resnet'),yolo=buildModel('yolo')
  assert.deepEqual(res.tensors.get('Stem.conv').shape,[1,64,112,112])
  for(const [i,expected] of [[3,[1,64,80,80]],[4,[1,128,40,40]],[5,[1,256,20,20]]]){
    const first=yolo.ops.find(o=>o.group==='detect-p'+i)
    assert.deepEqual(yolo.tensors.get(first.inputs[0]).shape,expected)
  }
})
test('conv geometry, independent groups, sample partial sums, depthwise packing and Halo',()=>{
  const dense=convolution([1,3,224,224],{kh:7,kw:7,stride:2,pad:3,dilation:1,groups:1,cout:64})
  assert.equal(dense.macs,118013952)
  const cfg={kh:3,kw:3,stride:1,pad:1,dilation:1,groups:4,cout:4}
  const dw=convolution([1,4,8,8],cfg)
  assert.deepEqual(dw.weights,[4,1,3,3])
  assert.equal(dw.work.k,9)
  assert.equal(dw.work.groups,4)
  const v=terms([1,4,8,8],cfg,0,0,3)
  assert.ok(v.values.every(x=>x.c===3))
  assert.equal(v.total,v.values.reduce((sum,t)=>sum+t.a*t.w,0))
  assert.equal(v.values.filter(t=>t.valid).length,4)
  assert.ok(depthwiseCycles(dw.work,defaultHardware,true)<depthwiseCycles(dw.work,defaultHardware,false))
  const trans=convolution([1,32,16,16],{kh:2,kw:2,stride:2,pad:0,dilation:1,groups:1,cout:16,transpose:true})
  assert.deepEqual(trans.out,[1,16,32,32])
  assert.deepEqual(trans.weights,[32,16,2,2])
  assert.deepEqual(tileFootprint(6,6,3,1,2),{ke:5,ih:10,iw:10,overlapH:4,overlapW:4})
})
test('padding, crop and shifted-window mask semantics',()=>{
  const naf=buildModel('nafnet',{...defaults('nafnet'),height:1080,width:1920})
  assert.deepEqual(naf.tensors.get('Stem.pad').shape,[1,3,1088,1920])
  assert.deepEqual(naf.tensors.get(naf.output).shape,[1,3,1080,1920])
  const sc=buildModel('scunet',{...defaults('scunet'),height:63,width:129})
  assert.deepEqual(sc.tensors.get('Stem.pad').shape,[1,3,64,192])
  assert.deepEqual(sc.tensors.get(sc.output).shape,[1,3,63,129])
  const base=windowGroups(8,4,0),shifted=windowGroups(8,4,2)
  assert.equal(new Set(shifted.map(x=>x.py*8+x.px)).size,64)
  assert.ok(base.every(x=>x.region===0))
  assert.notEqual(base[0].group,shifted[0].group)
  const key=shifted[0]
  assert.ok(shifted.some(t=>t.group===key.group&&t.region!==key.region))
})
function validTrace(trace) {
  const byId=new Map(trace.events.map(ev=>[ev.operator_id,ev]))
  for(const edge of trace.edges)assert.ok(byId.get(edge.from).end_cycle<=byId.get(edge.to).start_cycle,edge.to)
  for(const resource of ['MMP','MMP-T','VSP','SFU','AGU']){
    const work=trace.events.filter(e=>usesResource(e,resource)).sort((a,b)=>a.start_cycle-b.start_cycle)
    for(let i=1;i<work.length;i++)assert.ok(work[i-1].end_cycle<=work[i].start_cycle,resource)
  }
}
test('scheduler RAW, split reservation, tile fusion and SRAM model',()=>{
  const hw=defaultHardware,pair=budgetPartition(hw,.37)
  assert.equal(peakMacs(pair[0])+peakMacs(pair[1]),peakMacs(hw))
  for(const id of modelIds){
    const g=buildModel(id)
    const {trace}=modelSchedule(g,hw,hardware)
    validTrace(trace)
    assert.ok(criticalPath(trace)<=trace.total)
    const d=modelDiagram(g,'model','','',false,id).diagram
    const nodes=new Set(d.nodes.map(n=>n.id))
    assert.ok(d.edges.every(e=>nodes.has(e.from)&&nodes.has(e.to)))
  }
  const tiles=scTiles(16,64),shared=modelSchedule(tiles,hw,hardware)
  const split=modelSchedule(tiles,hw,{...hardware,split:'budget'})
  validTrace(split.trace)
  assert.ok(split.trace.events.some(e=>e.assigned_resource==='MMP-T'))
  assert.ok(split.trace.events.some(e=>e.reserved_resources?.includes('MMP-T')))
  assert.equal(totals(tiles).mac,shared.trace.events.reduce((n,e)=>n+(e.operator_type==='GEMM'?e.operation_count:0),0))
  for(const e of [0,1].map(i=>split.trace.events.find(e=>e.operator_id==='tile'+i+'.concat'))){
    assert.ok(e.predecessors.some(p=>p.endsWith('.cnn-res')))
    assert.ok(e.predecessors.some(p=>p.endsWith('.mlp-res')))
  }
  const finite=modelSchedule(tiles,hw,{...hardware,finite:true,sram:4096})
  validTrace(finite.trace)
  assert.ok(finite.trace.events.some(e=>usesResource(e,'AGU')))
  assert.ok(finite.trace.total>shared.trace.total)
  assert.ok(traffic(tiles,{...hardware,sram:4096}).total>traffic(tiles,{...hardware,sram:1<<25}).total)
  assert.ok(lifetime(tiles,16).peak>=2*lifetime(tiles,8).peak)
})

