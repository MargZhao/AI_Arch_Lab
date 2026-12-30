import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync,existsSync } from 'node:fs'
import { cases,defaultHardware,hardwareConfig,tensorExtent,tensorIndex,relevance } from '../src/topics/architecture/engine/spec.ts'
import { lpf,permutationCount,permutations,peAssignments,spatial,temporalCoordinate } from '../src/topics/architecture/engine/mapping.ts'
import { evaluate,search,simulateTick } from '../src/topics/architecture/engine/cost.ts'
const fixed='2ab7e56bb7257211461fdf629790cd1e50c3fb86'
const read=(p)=>JSON.parse(readFileSync(new URL(p,import.meta.url),'utf8'))
const axes=cases.gemm.defaults.map(dim=>[{dim,size:2}])
const configured=(shape=defaultHardware)=>spatial(cases.gemm,shape,axes)
const order=lpf(configured().remaining,6).after
test('ZigZag workload extents, Conv PR coordinates and independent heads',()=>{
  assert.deepEqual(tensorExtent(cases.conv,'I'),[1,2,6,6])
  assert.deepEqual(tensorExtent(cases.conv,'O'),[1,4,4,4])
  assert.deepEqual(tensorExtent(cases.qk,'O'),[2,4,4])
  assert.equal(configured().macs,128)
  assert.equal(spatial(cases.conv,defaultHardware,[]).macs,1152)
  assert.equal(spatial(cases.qk,defaultHardware,[]).macs,256)
  assert.equal(relevance(cases.conv,'I','OY'),'PR')
  assert.equal(relevance(cases.gemm,'O','K'),'IR')
  assert.deepEqual(tensorIndex(cases.conv,'I',{B:0,C:0,OY:1,OX:0,FY:0,FX:1}),
    tensorIndex(cases.conv,'I',{B:0,C:0,OY:0,OX:1,FY:1,FX:0}))
})
test('spatial assignment counts real work, handles padding and supports mixed OA axes',()=>{
  const hw={...defaultHardware,axes:[4,2,2]}
  const work={...cases.gemm,extents:{M:5,N:3,K:5}}
  const mixed=[[{dim:'M',size:2},{dim:'N',size:2}],[{dim:'N',size:2}],[{dim:'K',size:2}]]
  const s=spatial(work,hw,mixed)
  const lp=lpf(s.remaining,6).after
  const valid=Array.from({length:s.cycles},(_,i)=>peAssignments(work,s,hw,lp,i)).flat().filter(x=>!x.idle)
  assert.equal(valid.length,s.macs)
  assert.equal(new Set(valid.map(x=>JSON.stringify(x.index))).size,75)
  assert.equal(s.peak,16)
  assert.ok(s.utilization<1)
})
test('LOMA-inspired factorization, count and unique multiset generation',()=>{
  const primes=lpf({M:4,N:4,K:8},7)
  assert.equal(primes.count,210n)
  assert.equal(permutationCount(order),12n)
  assert.equal([...permutations(primes.after)].length,210)
  assert.deepEqual(lpf({M:4,N:4,K:8},3).after,[{dim:'M',size:4},{dim:'N',size:4},{dim:'K',size:8}])
  assert.deepEqual(temporalCoordinate(order,15),{M:1,N:1,K:3})
})
test('teaching memory enforces capacity/Even and Pareto uses feasible candidates',()=>{
  const hw={...defaultHardware,sram:384}
  const even=evaluate(cases.gemm,hw,{axes,order,even:true})
  const uneven=evaluate(cases.gemm,hw,{axes,order,even:false})
  assert.equal(even.total,140)
  assert.equal(uneven.total,36)
  assert.deepEqual(even.allocation.map(a=>a.prefix),[1,1,1])
  assert.deepEqual(uneven.allocation.map(a=>a.prefix),[3,3,4])
  assert.ok(uneven.totalBits<=hw.sram)
  const ticks=Array.from({length:uneven.timing.cycles},(_,i)=>simulateTick(cases.gemm,hw,order,uneven,i))
  const events=ticks.flatMap(t=>t.events)
  assert.equal(events.filter(e=>e.lane==='SRAM read').reduce((x,e)=>x+e.bits,0),uneven.allocation.reduce((x,a)=>x+a.reads,0))
  assert.equal(events.filter(e=>e.lane==='SRAM write').reduce((x,e)=>x+e.bits,0),uneven.allocation.reduce((x,a)=>x+a.writes,0))
  assert.ok(ticks.every(t=>t.events.every((event,i)=>i===0||event.start===t.events[i-1].end)))
  assert.equal(evaluate(cases.gemm,{...hw,sram:8},{axes,order,even:false}),null)
  const d=search(cases.gemm,hw,{axes,order,even:false},7,'EDP',true)
  assert.ok(d.candidates.length>0)
  assert.ok(d.frontier.every(p=>!d.candidates.some(q=>q.result.total<=p.result.total&&q.result.energy<=p.result.energy&&
    (q.result.total<p.result.total||q.result.energy<p.result.energy))))
})
test('native experiment provenance, GEMM reconciliation and cost decomposition',()=>{
  const data=read('../public/assets/zigzag/experiments.json')
  assert.equal(data.commit,fixed)
  assert.equal(data.dependencies['zigzag-dse'],'3.10.1')
  const expected=new Map([['gemm-uneven',[128,16,45]],['conv-uneven',[1152,144,355]],['qk-uneven',[256,32,98]],
    ['gemm-wide',[128,2,24]],['gemm-onnx',[128,16,57]]])
  for(const run of data.runs){
    assert.equal(run.source,'zigzag_real')
    const r=run.result
    if(expected.has(run.id))assert.deepEqual([r.macs,r.temporalCycles,r.total],expected.get(run.id))
    assert.equal(r.temporalCycles+r.stall+r.load+r.offload+r.drain,r.total)
    assert.ok(Math.abs(r.macEnergy+r.memoryEnergy-r.energy)<1e-6)
    assert.ok(run.candidates.some(c=>c.total===r.total&&c.energy===r.energy))
    assert.ok(existsSync(new URL('../public/assets/zigzag/'+run.native,import.meta.url)))
    assert.ok(run.callEvents.some(e=>e.function==='CostModelEvaluation.run'))
  }
  assert.deepEqual(data.runs.filter(r=>r.workloadFormat==='onnx').map(r=>r.result.macs),[128])
  const memoryPair=data.runs.filter(r=>r.id.startsWith('fixed-'))
  assert.deepEqual(memoryPair.map(r=>r.result.allocated.O[0].length),[1,0])
  assert.ok(memoryPair.every(r=>r.callEvents.some(e=>Array.isArray(e.stack))))
  const hardware=hardwareConfig(defaultHardware)
  assert.deepEqual(hardware.operational_array.sizes,[2,2,2])
  assert.equal(hardware.memories.sram.size,640)
  assert.equal(hardware.memories.sram.ports.flatMap(p=>p.allocation).length,12)
  const source=read('../src/topics/architecture/data/sources.json')
  assert.equal(source.repos.zigzag.commit,fixed)
  assert.ok(source.sources.every(r=>source.repos.zigzag.files.includes(r.path)&&/^L\d+-L\d+$/.test(r.line)))
})
