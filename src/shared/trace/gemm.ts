import type { Work } from '../tensor/types.ts'

export type GemmWork = Extract<Work, {kind:'GEMM'}>
export interface TileShape { mp:number; np:number; kp:number }
export const maxParallelism = 256
export const defaultMacBudget = 1024

export function gemmMacs({m,n,k,groups}:GemmWork) {
  return groups*m*n*k
}
export function tileCounts({m,n,k}:GemmWork,{mp,np,kp}:TileShape) {
  return [Math.ceil(m/mp),Math.ceil(n/np),Math.ceil(k/kp)] as const
}
export function gemmCycles(work:GemmWork,tile:TileShape) {
  const [m,n,k]=tileCounts(work,tile)
  return work.groups*m*n*k
}
export function peakMacs({mp,np,kp}:TileShape) {
  return mp*np*kp
}
export function gemmMapping(work:GemmWork,tile:TileShape) {
  const counts=tileCounts(work,tile)
  const cycles=gemmCycles(work,tile)
  const macs=gemmMacs(work)
  const peak=peakMacs(tile)
  return {counts,cycles,macs,peak,utilization:macs/(cycles*peak)}
}
export function tileRange(size:number,parallelism:number,index:number) {
  const start=index*parallelism
  const end=Math.min(start+parallelism,size)
  return {start,end,valid:end-start}
}
export function budgetTiles(budget=defaultMacBudget):TileShape[] {
  const divisors=Array.from({length:Math.min(budget,maxParallelism)},(_,i)=>i+1).filter(n=>budget%n===0)
  return divisors.flatMap(mp=>divisors.flatMap(np=>{
    const kp=budget/(mp*np)
    return Number.isInteger(kp)&&kp>=1&&kp<=maxParallelism?[{mp,np,kp}]:[]
  }))
}

