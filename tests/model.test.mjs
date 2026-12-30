import assert from 'node:assert/strict'
import { test } from 'node:test'
import { buildQwen,imageGeometry } from '../src/topics/vit/models/qwen.ts'
import { count,cost,defaultHardware,schedule,traceJson } from '../src/shared/trace/schedule.ts'
import { budgetTiles,gemmMapping,tileRange } from '../src/shared/trace/gemm.ts'
import { buildDit } from '../src/topics/dit/models/graph.ts'
import { defaultDit } from '../src/topics/dit/models/config.ts'
import { stepSpans,summary } from '../src/topics/dit/models/analysis.ts'
import { diagramFor } from '../src/topics/dit/diagrams/layouts.ts'
import { fullDiagram,qwenBlockDiagram,standardDiagram } from '../src/topics/vit/diagrams/layouts.ts'

const input={height:224,width:224}
test('processor: official pixels, explicit 224 override and nearest-even rounding',()=>{
  assert.deepEqual(imageGeometry({...input,keep224:false}),{H:256,W:256,gh:16,gw:16,N:256,merged:64})
  assert.deepEqual(imageGeometry({...input,keep224:true}),{H:224,W:224,gh:14,gw:14,N:196,merged:49})
  assert.equal(imageGeometry({height:272,width:336,keep224:false}).H,256)
  assert.equal(imageGeometry({height:272,width:336,keep224:false}).W,320)
  assert.throws(()=>imageGeometry({height:1,width:201,keep224:false}))
})
test('Qwen weights, shapes and traceable attention MACs',()=>{
  const graph=buildQwen({...input,keep224:true})
  const get=id=>graph.ops.find(op=>op.id===id)
  assert.equal(graph.blocks.length,12)
  assert.deepEqual(get('patch').weights.W,[768,3,2,16,16])
  assert.deepEqual(get('position').weights.E,[2304,768])
  assert.deepEqual(get('b0.qkv').weights.W,[2304,768])
  assert.deepEqual(get('b0.qk').outputs[0].shape,[1,12,196,196])
  assert.equal(count(get('b0.qk').work),12*196*196*64)
  assert.equal(count(get('b0.pv').work),12*196*64*196)
  assert.equal(cost(get('b0.qk').work,defaultHardware)[1],12*13*13*16)
  assert.deepEqual(get('merge.ln').weights.γ,[768])
  assert.deepEqual(get('merge.pack').inputs,['merge.ln'])
  assert.deepEqual(get('merge.fc1').weights.W,[3072,3072])
  assert.equal(get('merge.gelu.sfu').work.fn,'erf')
  assert.deepEqual(get('merge.fc2').weights.W,[1024,3072])
  assert.deepEqual(get('merge.fc2').outputs[0].shape,[49,1024])
})
test('RAW and exclusive resource invariants across block and full schedules',()=>{
  for(const [height,width] of [[224,224],[333,608],[8192,8192]]) {
    const graph=buildQwen({height,width,keep224:false})
    for(const {ops,external} of [graph,graph.blocks[0],graph.blocks.at(-1)]) {
      const trace=schedule([...ops].reverse(),external,defaultHardware)
      const events=new Map(trace.events.map(e=>[e.operator_id,e]))
      for(const edge of trace.edges) assert.ok(events.get(edge.from).end_cycle<=events.get(edge.to).start_cycle)
      for(const resource of ['MMP','VSP','SFU']) {
        const lane=trace.events.filter(e=>e.assigned_resource===resource).sort((a,b)=>a.start_cycle-b.start_cycle)
        assert.ok(lane.slice(1).every((e,i)=>e.start_cycle>=lane[i].end_cycle))
      }
      const exported=JSON.parse(traceJson(trace,defaultHardware,ops))
      assert.equal(exported.traceEvents.filter(e=>e.ph==='X'||e.ph==='i').length,ops.length)
    }
  }
})
test('diagram nodes uniquely identify operators and edges have valid endpoints',()=>{
  const graph=buildQwen({...input,keep224:false})
  for(const diagram of [fullDiagram(graph),qwenBlockDiagram(graph,0),standardDiagram()]) {
    const ids=new Set(diagram.nodes.map(n=>n.id))
    assert.equal(ids.size,diagram.nodes.length)
    assert.ok(diagram.edges.every(e=>ids.has(e.from)&&ids.has(e.to)))
  }
})

test('operator mapping matches the QKV reference and the scheduler for all vision GEMMs',()=>{
  const graph=buildQwen({...input,keep224:true})
  const trace=schedule(graph.ops,graph.external,defaultHardware)
  const ops=graph.ops.filter(op=>op.work.kind==='GEMM')
  for(const op of ops){
    const metrics=gemmMapping(op.work,defaultHardware)
    const event=trace.events.find(e=>e.operator_id===op.id)
    assert.equal(metrics.macs,event.operation_count)
    assert.equal(metrics.cycles,event.duration_cycles)
  }
  const metrics=gemmMapping(ops.find(op=>op.id==='b0.qkv').work,defaultHardware)
  assert.deepEqual(metrics.counts,[13,144,192])
  assert.equal(metrics.macs,346816512)
  assert.equal(metrics.cycles,359424)
  assert.equal(metrics.peak,1024)
  assert.equal(metrics.cycles/defaultHardware.mhz,599.04)
  assert.equal((metrics.utilization*100).toFixed(2),'94.23')
  assert.deepEqual(tileRange(196,16,12),{start:192,end:196,valid:4})
  assert.ok(budgetTiles().every(({mp,np,kp})=>mp*np*kp===1024))
  const qk=ops.find(op=>op.id==='b0.qk').work
  assert.equal(gemmMapping(qk,defaultHardware).cycles,12*13*13*16)
})

test('DiT-B/2 reference operator MACs, conditional dimensions and three core levels',()=>{
  const graph=buildDit(defaultDit)
  const byId=new Map(graph.ops.map(op=>[op.id,op]))
  assert.deepEqual(graph.external[0].shape,[1,4,32,32])
  assert.deepEqual(byId.get('patchify').outputs[0].shape,[1,256,16])
  assert.deepEqual(byId.get('patch').outputs[0].shape,[1,256,768])
  assert.deepEqual(byId.get('b0.qkv').weights.W,[2304,768])
  assert.deepEqual(byId.get('b0.heads').outputs.map(t=>t.shape),Array(3).fill([1,12,256,64]))
  assert.deepEqual(byId.get('b0.qk').outputs[0].shape,[1,12,256,256])
  assert.deepEqual(byId.get('b0.split').outputs.map(t=>t.shape),Array(6).fill([1,768]))
  assert.deepEqual(byId.get('b0.r2').outputs[0].shape,[1,256,768])
  assert.deepEqual(byId.get('unpatch').outputs[0].shape,[1,8,32,32])
  for(const [key,expected] of Object.entries({qkv:452984832,qk:50331648,pv:50331648,proj:150994944,fc1:603979776,fc2:603979776,mod:3538944})){
    assert.equal(count(byId.get('b0.'+key).work),expected,key)
  }
  const stats=summary(graph)
  assert.equal(stats.core,1912602624)
  assert.equal(stats.coreStack,22951231488)
  assert.equal(stats.coreGeneration,1147561574400)
  assert.ok(stats.forward>stats.coreStack)
  assert.equal(stats.generation,50*stats.forward)
  assert.equal(Object.values(stats.category).reduce((a,b)=>a+b),stats.forward)
})

test('DiT CFG, sigma, resolution scaling and dependent sampling spans',()=>{
  const base=buildDit(defaultDit), cfg=buildDit({...defaultDit,cfg:true,steps:3})
  const resized=buildDit({...defaultDit,height:512,width:512,sigma:false})
  const get=(g,key)=>g.ops.find(op=>op.id===key)
  assert.equal(cfg.dim.B,1)
  assert.equal(cfg.dim.A,2)
  assert.equal(summary(cfg).forward,2*summary(base).forward)
  assert.equal(summary(cfg).generation,3*summary(cfg).forward)
  assert.equal(get(cfg,'b0.qk').work.groups,24)
  assert.deepEqual(get(cfg,'scheduler').inputs,['latent','cfg','timestep'])
  assert.deepEqual(get(resized,'unpatch').outputs[0].shape,[1,4,64,64])
  assert.equal(resized.dim.N,base.dim.N*4)
  assert.equal(count(get(resized,'b0.proj').work),4*count(get(base,'b0.proj').work))
  assert.equal(count(get(resized,'b0.qk').work),16*count(get(base,'b0.qk').work))
  assert.equal(count(get(resized,'b0.mod').work),count(get(base,'b0.mod').work))
  const trace=schedule([...cfg.ops].reverse(),cfg.external,defaultHardware)
  const rows=stepSpans(trace.total,cfg.dim.T)
  assert.deepEqual(rows.slice(1).map(r=>r.input),rows.slice(0,-1).map(r=>r.output))
  assert.equal(rows.at(-1).end,trace.total*3)
  const events=new Map(trace.events.map(e=>[e.operator_id,e]))
  for(const e of trace.edges)assert.ok(events.get(e.from).end_cycle<=events.get(e.to).start_cycle)
  for(const lane of ['MMP','VSP','SFU']){
    const items=trace.events.filter(e=>e.assigned_resource===lane).sort((a,b)=>a.start_cycle-b.start_cycle)
    assert.ok(items.slice(1).every((e,i)=>e.start_cycle>=items[i].end_cycle))
  }
  assert.ok(events.get('condition').end_cycle<=events.get('b11.mod').start_cycle)
  assert.ok(events.get('b10.r2').end_cycle<=events.get('b11.ln1.sum').start_cycle)
})

test('each DiT diagram has unique node IDs and defined edge endpoints',()=>{
  const graph=buildDit(defaultDit)
  for(const view of ['system','forward','block','adaln','attention','mlp','norm','softmax']){
    const {nodes,edges}=diagramFor(graph,view,0)
    const ids=new Set(nodes.map(n=>n.id))
    assert.equal(ids.size,nodes.length,view)
    assert.ok(edges.every(e=>ids.has(e.from)&&ids.has(e.to)),view)
  }
})

