import katex from 'katex'
import 'katex/dist/katex.min.css'
export const math=(formula:string)=>katex.renderToString(formula,{throwOnError:false,displayMode:false,output:'htmlAndMathml'})

