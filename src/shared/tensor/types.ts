export type Shape = readonly (number | string)[]
export interface TensorSpec { id: string; shape: Shape; layout?: string }
export type Resource = 'MMP' | 'VSP' | 'SFU' | 'AGU' | 'MMP-T'
export type Special = 'exp' | 'rsqrt' | 'reciprocal' | 'tanh' | 'erf' | 'sin' | 'cos'
export type Work =
  | { kind: 'GEMM'; m: number; n: number; k: number; groups: number }
  | { kind: 'Elementwise'; elements: number; passes: number }
  | { kind: 'Reduction'; rows: number; width: number }
  | { kind: 'Special'; elements: number; fn: Special }
  | { kind: 'Layout' }
export interface OperatorSpec {
  id: string; name: string; inputs: string[]; outputs: TensorSpec[]
  weights?: Record<string, Shape>; work: Work; formula: string; detail: string
  group?: string
}
export interface DependencyEdge { from: string; to: string; tensor: string }
export interface Reference { category: string; title: string; url: string; difficulty: string; why: string; section: string }
export const shape = (dims: Shape) => '[' + dims.join(', ') + ']'
export const layout: Work = { kind: 'Layout' }

