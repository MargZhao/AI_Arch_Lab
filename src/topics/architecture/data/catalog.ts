import catalog from './sources.json' with {type:'json'}
export const repositories=catalog.repos
export const manifest=repositories.zigzag
export const sourceMap=new Map(catalog.sources.map(source=>[source.id,source]))
export type Source=typeof catalog.sources[number]
export const sourceUrl=(path:string,line='')=>manifest.url+'/blob/'+manifest.commit+'/'+path+(line?'#'+line:'')
export const moduleUrl=(module:string,line=0)=>sourceUrl(module.replaceAll('.','/')+'.py',line?'L'+line:'')
export const assetRoot=import.meta.env.BASE_URL+'assets/zigzag/'
